"""The core of the real-time engine (Phase 7, step 7.2; TD-58): chunks in, a score per cardiac cycle out.

    chunk -> (warm-up: reference amplitudes from the first `reference_s` seconds) -> PhaseFeaturePipeline (filters, R peaks, cycles, phase features)
          -> window R - pre .. R + post of the FILTERED signal (from a ring buffer) / the reference R height -> the frozen model

It is the same code as the offline path (`extract_record_features`, `build_cycle_set`, `model.score`): the pipeline objects are the ones of training and evaluation (TD-05) and the
window and the input are cut exactly as in `features.cycle_sets`. A cycle is scored as soon as its window and its phase features exist (offline `ready` of the input variant); a cycle
whose window does not fit in the stream, or whose features are not covered (inputs B, C), is reported with `scorable = False` and a NaN score, never silently dropped. The score has no
label and no threshold: the decision is step 7.3. Models of K > 1 cycles are refused (TD-55: they are not allowed into the prototype).

WARM-UP: the reference (robust scale, R height, phase reference amplitudes; TD-30) is taken from the first `reference_s` seconds, as in the offline path, so nothing is scored until that
much signal has arrived (then the cycles of the warm-up are scored at once). `score_seconds` and `feed_seconds` record the wall time spent, as a basis for Exp. 7; they are not a latency result.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ecg_phase_ai.config import AppConfig
from ecg_phase_ai.features import CycleSet, ready_at
from ecg_phase_ai.models.base import usable_rows
from ecg_phase_ai.pipeline import VARIANTS, PhaseFeaturePipeline, compute_phase_reference, compute_reference

from .ring_buffer import RingBuffer
from .sources import Chunk, StreamError

REFERENCE_S = 15.0


@dataclass(frozen=True)
class CycleScore:
    index: int  # number of the cycle's beat in the stream
    r_sample: int
    rr_prev: int  # samples
    rr_next: int
    score: float  # NaN if not scorable
    scorable: bool
    known_at: int  # sample number from which the input of the model is known (as the offline `ready`)
    scored_at: int  # samples received when the score was made (>= known_at + 1 unless the window ended the stream)


class StreamingScorer:
    def __init__(self, config: AppConfig, fs: float, model, *, reference_s: float = REFERENCE_S):
        if not np.isfinite(fs) or fs <= 0:
            raise StreamError(f"the sampling rate must be positive, got {fs}")
        if not np.isfinite(reference_s) or reference_s <= 0:
            raise StreamError(f"reference_s must be positive, got {reference_s}")
        if int(getattr(model, "context_k", 1)) > 1:
            raise StreamError("models of windows of K > 1 cycles are not allowed in the engine (TD-55)")
        self.config, self.fs, self.model, self.reference_s = config, float(fs), model, float(reference_s)
        self.pre_n, self.post_n = int(round(config.cycles.pre_s * fs)), int(round(config.cycles.post_s * fs))
        self._pv = model.phase_variant if model.input_variant != "a" else "v1"
        self.reset()

    def reset(self) -> None:
        """Forget the stream (a restart): the next chunk must start at sample 0 and the reference is taken again."""
        self.total = 0
        self.ready = False  # the reference has been computed and the pipeline built
        self._held: list[np.ndarray] = []
        self._pipe: PhaseFeaturePipeline | None = None
        self._ring = RingBuffer.for_seconds(max(self.config.streaming.ring_buffer_s, 3 * (self.pre_n + self.post_n) / self.fs), self.fs)
        self._feat: dict[str, dict[int, object]] = {v: {} for v in VARIANTS}
        self._pending: list[int] = []  # cycle numbers waiting for their window or features
        self._done: set[int] = set()  # cycle numbers already scored
        self.qrs_height = float("nan")
        self.n_scored = 0
        self.feed_seconds: list[float] = []  # wall time of every `feed` call that did the processing
        self.score_seconds = 0.0  # wall time of model scoring only

    def _start(self) -> list[CycleScore]:
        x = np.concatenate(self._held)
        ref_signal = x[: int(self.reference_s * self.fs)]
        ref = compute_reference(self.config, self.fs, ref_signal)
        phase_ref = compute_phase_reference(self.config, self.fs, ref_signal)
        self._pipe = PhaseFeaturePipeline(self.config, self.fs, scale=ref.scale, qrs_height=ref.qrs_height, phase_reference=phase_ref)
        self.qrs_height, self.ready = ref.qrs_height, True
        held, self._held = x, []
        out: list[CycleScore] = []
        for a in range(0, len(held), 360):
            out += self._process(held[a:a + 360], a)
        return out

    def feed(self, chunk: Chunk) -> list[CycleScore]:
        """Take the next chunk; the scores of the cycles that became ready (in cycle order; empty during the warm-up)."""
        if abs(chunk.fs - self.fs) > 1e-9:
            raise StreamError(f"the chunk has sampling rate {chunk.fs}, the scorer {self.fs}")
        if chunk.start != self._expected():
            raise StreamError(f"the chunk starts at sample {chunk.start}, but {self._expected()} was expected (a gap or an overlap)")
        t0 = time.perf_counter()
        if not self.ready:
            self._held.append(np.asarray(chunk.samples, dtype=np.float64))
            if sum(len(h) for h in self._held) < int(self.reference_s * self.fs):
                return []
            result = self._start()
        else:
            result = self._process(np.asarray(chunk.samples, dtype=np.float64), chunk.start)
        self.feed_seconds.append(time.perf_counter() - t0)
        return result

    def _expected(self) -> int:
        return self.total if self.ready else sum(len(h) for h in self._held)

    def _process(self, x: np.ndarray, start: int) -> list[CycleScore]:
        out, features = self._pipe.process(x)
        self._ring.push(Chunk(out.start, out.signal, self.fs))
        self.total = out.start + len(out.signal)
        for v in VARIANTS:
            for f in features[v]:
                self._feat[v][f.index] = f
        both = set(self._feat["v1"]) & set(self._feat["v2"])
        self._pending += sorted(i for i in both if i not in self._done and i not in self._pending)
        return self._score_ready()

    def _score_ready(self) -> list[CycleScore]:
        ready_idx = []
        for i in sorted(self._pending):
            f = self._feat["v1"][i]
            if self.total >= f.r_sample + self.post_n or f.r_sample - self.pre_n < 0:
                ready_idx.append(i)
        if not ready_idx:
            return []
        cs = self._cycle_set(ready_idx)
        use = usable_rows(cs, self.model.input_variant, self.model.phase_variant)
        scores = np.full(len(ready_idx), np.nan)
        rows = np.flatnonzero(use)
        if len(rows):
            t0 = time.perf_counter()
            scores[rows] = np.asarray(self.model.score(cs, rows), dtype=np.float64)
            self.score_seconds += time.perf_counter() - t0
        known = ready_at(cs, self.model.input_variant, self._pv)
        result = [CycleScore(int(cs.index[k]), int(cs.r_sample[k]), int(cs.rr_prev[k]), int(cs.rr_next[k]), float(scores[k]), bool(use[k]), int(known[k]), self.total)
                  for k in range(len(ready_idx))]
        for i in ready_idx:
            self._pending.remove(i)
            self._done.add(i)
            for v in VARIANTS:
                self._feat[v].pop(i, None)
        self.n_scored += len(result)
        return result

    def _cycle_set(self, idx: list[int]) -> CycleSet:
        """The cycles `idx` as a cycle set, built exactly as `features.cycle_sets.build_cycle_set` builds it (the window is cut from the filtered signal)."""
        f1 = [self._feat["v1"][i] for i in idx]
        n = len(idx)
        r = np.array([f.r_sample for f in f1], dtype=np.int64)
        starts, stops = r - self.pre_n, r + self.post_n
        ok = (starts >= 0) & (stops <= self.total) & (starts >= self._ring.oldest)
        seg = np.zeros((n, self.pre_n + self.post_n), dtype=np.float32)
        for k in np.flatnonzero(ok):
            seg[k] = self._ring.window(int(starts[k]), int(stops[k])) / self.qrs_height
        complete = np.array([f.complete_at for f in f1], dtype=np.int64)
        ready_a = np.maximum(complete, stops - 1)
        ready = {"a": ready_a}
        for v in VARIANTS:
            fv = [self._feat[v][i] for i in idx]
            ra = np.array([f.ready_at for f in fv], dtype=np.int64)
            ready[f"b_{v}"] = ra
            ready[f"c_{v}"] = np.maximum(ready_a, ra)
        feats = {v: [self._feat[v][i] for i in idx] for v in VARIANTS}
        return CycleSet(
            record_id="stream", source="stream", fs=self.fs, pre_n=self.pre_n, post_n=self.post_n, qrs_height=self.qrs_height,
            index=np.array(idx, dtype=np.int64), r_sample=r, rr_prev=np.array([f.rr_prev for f in f1], dtype=np.int64),
            rr_next=np.array([f.rr_next for f in f1], dtype=np.int64), complete_at=complete, window_ok=ok, segments=seg,
            label=np.zeros(n, dtype=np.int8), anomaly_type=np.zeros(n, dtype=np.int16), severity=np.zeros(n, dtype=np.int8), symbol=np.full(n, "", dtype="U2"),
            covered={v: np.array([f.covered for f in feats[v]], dtype=bool) for v in VARIANTS},
            values={v: np.array([f.values for f in feats[v]], dtype=np.float64).reshape(n, -1) for v in VARIANTS},
            defined={v: np.array([f.defined for f in feats[v]], dtype=bool).reshape(n, -1) for v in VARIANTS}, ready=ready)

    def finish(self) -> list[CycleScore]:
        """The end of the stream: cycles still waiting (their window would end after the stream) are reported as not scorable, as offline (`window_ok` False). Nothing is guessed."""
        if not self.ready:
            return []
        out = []
        for i in sorted(self._pending):
            f = self._feat["v1"][i]
            out.append(CycleScore(i, int(f.r_sample), int(f.rr_prev), int(f.rr_next), float("nan"), False, int(max(f.complete_at, f.r_sample + self.post_n - 1)), self.total))
        self._pending.clear()
        return out

