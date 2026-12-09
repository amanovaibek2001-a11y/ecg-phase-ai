"""MIT-BIH Arrhythmia Database: loading, labels and the split by record (step 3.4, TD-07, TD-28).

The rules here were fixed after looking at the database (`scripts/inspect_mitbih.py`, summary in
`data/metadata/mitbih_summary.json`); the reasons are in docs/TECHNICAL_DECISIONS.md (TD-28).

* Channel: chosen BY NAME (`MLII`), never by position (in record 114 MLII is the second channel).
* Records with paced beats (annotation `/`: 102, 104, 107, 217) are excluded, with the reason written down.
* True beats = beat annotations only (`BEAT_SYMBOLS`). Rhythm changes, noise marks, non-conducted P waves, flutter
  waves and comments are not beats.
* Window label (strict rule): artifact if a noise mark (`~`, `|`) lies inside the window; otherwise normal if
  every beat is `N`; pathology if at least one beat is not `N`; empty if there is no beat. Bundle branch block
  beats (`L`, `R`) therefore count as not normal.
* The split is made by record, separately inside three groups by the share of `N` beats, from a fixed seed.

wfdb is imported only when a record is read, so the label and split rules work (and are tested) without it.
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .io import DatasetError
from .synthetic import SPLITS, split_counts

DATABASE = "mitdb"
CHANNEL = "MLII"
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ?")  # beat annotations (PhysioNet annotation codes)
NORMAL_SYMBOL = "N"
PACED_SYMBOL = "/"  # a record with at least one paced beat is a paced record
NOISE_SYMBOLS = frozenset("~|")  # signal quality change, isolated artifact
GROUPS = ("mostly_normal", "mixed", "mostly_abnormal")
MOSTLY_NORMAL_SHARE = 0.9  # share of N beats at or above which a record is "mostly normal"
MIXED_SHARE = 0.3  # share at or above which (and below the previous) a record is "mixed"
DEFAULT_FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
DEFAULT_SEED = 42
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class MitbihRecord:
    """One record: one channel of the signal and its annotations (sample indices are absolute)."""

    record_id: str
    fs: float
    channel: str
    signal: np.ndarray  # millivolts, float64
    beat_samples: np.ndarray
    beat_symbols: np.ndarray  # one character per beat
    noise_samples: np.ndarray
    noise_symbols: np.ndarray

    @property
    def n_samples(self) -> int:
        return len(self.signal)


# ------------------------------------------------------------------ reading
def _read_annotations(path: str):
    import wfdb

    if hasattr(wfdb, "read_annotations"):  # wfdb 6
        return wfdb.read_annotations(path, annotator="atr")
    return wfdb.rdann(path, "atr")  # wfdb 4 and 5


def decode_212(path: str, channel: str) -> np.ndarray:
    """Read one channel of a format-212 record straight from its .dat file (fallback for a wfdb 6 reading bug).

    wfdb 6 fails on some MIT-BIH records (105) in the format-212 block conversion ("operands could not be
    broadcast together"). Format 212 is simple: 3 bytes carry 2 samples of 12 bits, two's complement, the samples of
    the signals alternate. Physical value = (adc - baseline) / gain, both from the header. Only the plain layout of the
    database is accepted (one file, one sample per frame, no byte offset); anything else is an error, not a guess.
    """
    import wfdb

    header = wfdb.rdheader(path)
    n_sig = len(header.sig_name)
    if len(set(header.file_name)) != 1 or set(header.fmt) != {"212"} or n_sig != 2:
        raise DatasetError(f"cannot decode {path} by hand: expected two signals of format 212 in one file")
    if any(int(s) != 1 for s in (header.samps_per_frame or [1] * n_sig)) or any(int(o or 0) != 0 for o in (header.byte_offset or [0] * n_sig)):
        raise DatasetError(f"cannot decode {path} by hand: samples per frame or byte offset not standard")
    k = list(header.sig_name).index(channel)
    raw = np.fromfile(Path(path).parent / header.file_name[0], dtype=np.uint8)
    frames = int(header.sig_len)
    need = frames * 3  # 2 signals x 12 bits = 3 bytes per frame
    if len(raw) < need:
        raise DatasetError(f"cannot decode {path} by hand: file has {len(raw)} bytes, {need} needed")
    b = raw[:need].reshape(-1, 3).astype(np.int32)
    first = b[:, 0] + 256 * (b[:, 1] & 0x0F)
    second = b[:, 2] + 256 * ((b[:, 1] & 0xF0) >> 4)
    adc = (first, second)[k]
    adc = np.where(adc > 2047, adc - 4096, adc)
    baseline = header.baseline[k] if header.baseline and header.baseline[k] is not None else header.adc_zero[k]
    return (adc - baseline) / float(header.adc_gain[k])


def split_annotations(samples, symbols) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(beat samples, beat symbols, noise samples, noise symbols); other annotations are dropped."""
    samples = np.asarray(samples, dtype=np.int64)
    symbols = np.asarray(list(symbols), dtype="U1")
    beat = np.isin(symbols, list(BEAT_SYMBOLS))
    noise = np.isin(symbols, list(NOISE_SYMBOLS))
    return samples[beat], symbols[beat], samples[noise], symbols[noise]


def load_mitbih_record(directory: str | Path, record_id: str, channel: str = CHANNEL) -> MitbihRecord:
    """Read a record; raises DatasetError if files are missing or the channel is not in the record."""
    import wfdb

    path = str(Path(directory) / record_id)
    if not (Path(directory) / f"{record_id}.hea").is_file():
        raise DatasetError(f"record {record_id} is not in {directory}; run scripts/inspect_mitbih.py")
    try:
        header = wfdb.rdheader(path)
        if channel not in header.sig_name:
            raise DatasetError(f"record {record_id} has no channel {channel} (channels: {header.sig_name})")
        with warnings.catch_warnings():  # wfdb 6 deprecates the name rdrecord but still supports it
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                signal = np.asarray(wfdb.rdrecord(path, channel_names=[channel]).p_signal[:, 0], dtype=np.float64)
            except ValueError as exc:
                if "broadcast" not in str(exc):
                    raise
                signal = decode_212(path, channel)  # wfdb 6 bug in the format-212 reader, see decode_212
        ann = _read_annotations(path)
    except DatasetError:
        raise
    except Exception as exc:  # damaged file
        raise DatasetError(f"record {record_id} could not be read: {exc}") from exc
    if not np.all(np.isfinite(signal)):
        raise DatasetError(f"record {record_id} contains non-finite samples")
    bs, bsym, ns, nsym = split_annotations(ann.sample, ann.symbol)
    return MitbihRecord(record_id, float(header.fs), channel, signal, bs, bsym, ns, nsym)


def record_stats(directory: str | Path, record_id: str) -> dict:
    """Statistics of a record from its header and annotations only (the signal is not read)."""
    import wfdb

    path = str(Path(directory) / record_id)
    header = wfdb.rdheader(path)
    ann = _read_annotations(path)
    all_symbols = Counter(ann.symbol)
    _, bsym, _, nsym = split_annotations(ann.sample, ann.symbol)
    return {
        "channels": list(header.sig_name),
        "fs": float(header.fs),
        "n_samples": int(header.sig_len),
        "n_beats": int(len(bsym)),
        "n_normal": int(np.sum(bsym == NORMAL_SYMBOL)),
        "n_noise_marks": int(len(nsym)),
        "paced": all_symbols.get(PACED_SYMBOL, 0) > 0,
        "symbols": dict(sorted(all_symbols.items())),
    }


# ------------------------------------------------------------------ window labels
def window_label(record: MitbihRecord, start: int, stop: int) -> str:
    """'artifact' | 'normal' | 'pathology' | 'empty' for the window [start, stop) (rule in the module docstring)."""
    if stop <= start:
        raise ValueError("an empty window")
    if np.any((record.noise_samples >= start) & (record.noise_samples < stop)):
        return "artifact"
    inside = (record.beat_samples >= start) & (record.beat_samples < stop)
    if not inside.any():
        return "empty"
    return "normal" if np.all(record.beat_symbols[inside] == NORMAL_SYMBOL) else "pathology"


def label_windows(record: MitbihRecord, length: int, hop: int) -> tuple[np.ndarray, list[str]]:
    """Start samples and labels of all complete windows of `length` samples with step `hop`."""
    if length <= 0 or hop <= 0:
        raise ValueError("length and hop must be positive")
    starts = np.arange(0, record.n_samples - length + 1, hop)
    return starts, [window_label(record, int(s), int(s) + length) for s in starts]


# ------------------------------------------------------------------ protocol (split by record)
def record_group(n_beats: int, n_normal: int) -> str:
    share = n_normal / n_beats if n_beats else 0.0
    if share >= MOSTLY_NORMAL_SHARE:
        return "mostly_normal"
    return "mixed" if share >= MIXED_SHARE else "mostly_abnormal"


def build_protocol(
    stats: Mapping[str, Mapping],
    *,
    seed: int = DEFAULT_SEED,
    fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
    channel: str = CHANNEL,
) -> dict:
    """Exclude records without the channel or with paced beats, then split by record inside the three groups."""
    if abs(sum(fractions[s] for s in SPLITS) - 1.0) > 1e-9:
        raise DatasetError("the split fractions must sum to 1")
    excluded: dict[str, str] = {}
    groups: dict[str, list[str]] = {g: [] for g in GROUPS}
    for rid in sorted(stats):
        s = stats[rid]
        if channel not in s["channels"]:
            excluded[rid] = f"no channel {channel}"
        elif s["paced"]:
            excluded[rid] = "paced beats"
        elif s["n_beats"] == 0:
            excluded[rid] = "no beat annotations"
        else:
            groups[record_group(s["n_beats"], s["n_normal"])].append(rid)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7]))
    splits: dict[str, list[str]] = {name: [] for name in SPLITS}
    group_of: dict[str, str] = {}
    for g in GROUPS:
        ids = groups[g]
        order = rng.permutation(len(ids))
        counts = split_counts(len(ids), fractions)
        position = 0
        for name in SPLITS:
            for i in order[position : position + counts[name]]:
                splits[name].append(ids[int(i)])
            position += counts[name]
        for rid in ids:
            group_of[rid] = g
    for name in SPLITS:
        splits[name].sort()
    protocol = {
        "version": PROTOCOL_VERSION,
        "database": DATABASE,
        "channel": channel,
        "seed": int(seed),
        "fractions": {k: float(fractions[k]) for k in SPLITS},
        "rules": {
            "beat_symbols": "".join(sorted(BEAT_SYMBOLS)),
            "noise_symbols": "".join(sorted(NOISE_SYMBOLS)),
            "normal_symbol": NORMAL_SYMBOL,
            "excluded": "records without the channel or with paced beats",
            "groups": {"mostly_normal": f"N share >= {MOSTLY_NORMAL_SHARE}", "mixed": f"N share >= {MIXED_SHARE}", "mostly_abnormal": "otherwise"},
            "window_label": "artifact if a noise mark is inside; normal if all beats are N; pathology if any beat is not N; empty if no beat",
        },
        "excluded": excluded,
        "group_of": dict(sorted(group_of.items())),
        "splits": splits,
        "stats": {rid: {k: v for k, v in stats[rid].items() if k != "symbols"} for rid in sorted(stats)},
    }
    verify_protocol(protocol)
    return protocol


def verify_protocol(protocol: Mapping) -> None:
    """Every included record is in exactly one split; excluded records are in none."""
    seen: dict[str, str] = {}
    for name in SPLITS:
        for rid in protocol["splits"][name]:
            if rid in seen:
                raise DatasetError(f"record {rid} is in both {seen[rid]} and {name}")
            seen[rid] = name
    leaked = sorted(set(seen) & set(protocol["excluded"]))
    if leaked:
        raise DatasetError(f"excluded records are in a split: {leaked}")
    expected = set(protocol["group_of"])
    if set(seen) != expected:
        raise DatasetError(f"records not assigned to a split: {sorted(expected - set(seen))}; unknown: {sorted(set(seen) - expected)}")


def save_protocol(protocol: Mapping, path: str | Path) -> None:
    verify_protocol(protocol)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol, indent=1, ensure_ascii=False), encoding="utf-8")


def load_protocol(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"{path} not found; run scripts/build_mitbih_protocol.py")
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path} is not valid JSON: {exc}") from exc
    if protocol.get("version") != PROTOCOL_VERSION:
        raise DatasetError(f"{path}: unsupported protocol version {protocol.get('version')!r}")
    verify_protocol(protocol)
    return protocol
