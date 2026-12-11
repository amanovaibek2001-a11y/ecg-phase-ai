"""Step 3.4: MIT-BIH loader, label rules and the split by record (tested on small files written with wfdb)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

wfdb = pytest.importorskip("wfdb")

from ecg_phase_ai.config import load_config
from ecg_phase_ai.cycle_analysis import match_beats
from ecg_phase_ai.datasets import (
    DatasetError,
    MitbihRecord,
    build_protocol,
    label_windows,
    load_mitbih_record,
    load_protocol,
    record_stats,
    save_protocol,
    verify_protocol,
    window_label,
)
from ecg_phase_ai.datasets.mitbih import BEAT_SYMBOLS, record_group, split_annotations
from ecg_phase_ai.generator import generate_normal_ecg

FS = 360.0
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mitdir(tmp_path_factory):
    """Two small MIT-BIH-like records: 100 (MLII second, like record 114) and 200 (no MLII, paced)."""
    d = tmp_path_factory.mktemp("mit")
    cfg = load_config()
    sim = generate_normal_ecg(cfg, 40.0, heart_rate_bpm=75.0, seed=1)
    sig = np.column_stack([sim.signal, sim.signal * 0.5])  # V1 first, MLII second, MLII has half amplitude
    wfdb.wrsamp("100", fs=360, units=["mV", "mV"], sig_name=["V1", "MLII"], p_signal=sig, fmt=["16", "16"], write_dir=str(d))
    r = sim.r_samples
    symbols = np.array(["N"] * len(r))
    symbols[3] = "V"
    symbols[6] = "L"
    samples = np.concatenate([r, [1000, 5000, 9000]])  # a rhythm change, a noise mark, a non-conducted P
    symbols = np.concatenate([symbols, ["+", "~", "x"]])
    order = np.argsort(samples)
    wfdb.wrann("100", "atr", samples[order], symbols[order], write_dir=str(d))
    wfdb.wrsamp("200", fs=360, units=["mV", "mV"], sig_name=["V5", "V2"], p_signal=sig, fmt=["16", "16"], write_dir=str(d))
    wfdb.wrann("200", "atr", r, np.array(["/"] * len(r)), write_dir=str(d))
    return d, sim


# ---------------------------------------------------------------- annotations
def test_split_annotations_keeps_beats_and_noise_only():
    samples = [10, 20, 30, 40, 50, 60, 70]
    symbols = ["N", "+", "V", "~", "x", "|", '"']
    bs, bsym, ns, nsym = split_annotations(samples, symbols)
    assert list(bs) == [10, 30] and list(bsym) == ["N", "V"]
    assert list(ns) == [40, 60] and list(nsym) == ["~", "|"]


def test_beat_symbols_exclude_non_beats():
    for symbol in "+~|x[]!\"":
        assert symbol not in BEAT_SYMBOLS
    for symbol in "NLRVAFfj/":
        assert symbol in BEAT_SYMBOLS


# ---------------------------------------------------------------- reading
def test_channel_is_chosen_by_name_not_position(mitdir):
    d, sim = mitdir
    rec = load_mitbih_record(d, "100")
    assert rec.channel == "MLII" and rec.fs == FS
    assert np.max(np.abs(rec.signal - sim.signal * 0.5)) < 1e-3  # the second channel was read
    assert len(rec.beat_samples) == len(sim.r_samples)
    assert set(rec.beat_symbols) == {"N", "V", "L"}
    assert list(rec.noise_samples) == [5000] and list(rec.noise_symbols) == ["~"]


def test_missing_channel_and_missing_record_raise(mitdir):
    d, _ = mitdir
    with pytest.raises(DatasetError, match="no channel MLII"):
        load_mitbih_record(d, "200")
    with pytest.raises(DatasetError, match="not in"):
        load_mitbih_record(d, "999")


def test_record_stats(mitdir):
    d, sim = mitdir
    a, b = record_stats(d, "100"), record_stats(d, "200")
    assert a["channels"] == ["V1", "MLII"] and not a["paced"]
    assert a["n_beats"] == len(sim.r_samples) and a["n_normal"] == a["n_beats"] - 2
    assert a["n_noise_marks"] == 1
    assert b["paced"] and b["symbols"] == {"/": len(sim.r_samples)}


# ---------------------------------------------------------------- window labels
def make_record(beats, noise=()):
    beats = list(beats)
    return MitbihRecord(
        "x", FS, "MLII", np.zeros(10000),
        np.array([s for s, _ in beats], dtype=np.int64), np.array([c for _, c in beats], dtype="U1"),
        np.array([s for s, _ in noise], dtype=np.int64), np.array([c for _, c in noise], dtype="U1"),
    )


def test_window_label_rules():
    rec = make_record([(100, "N"), (500, "N"), (900, "V"), (1500, "L"), (3000, "N")], noise=[(2500, "~")])
    assert window_label(rec, 0, 800) == "normal"
    assert window_label(rec, 0, 1000) == "pathology"  # a V beat inside
    assert window_label(rec, 1400, 1600) == "pathology"  # L (bundle branch block) is not normal under the strict rule
    assert window_label(rec, 2000, 2400) == "empty"  # no beat
    assert window_label(rec, 2400, 3100) == "artifact"  # noise mark wins over beats
    assert window_label(rec, 3000, 3001) == "normal"  # [start, stop): the start is inside
    assert window_label(rec, 0, 100) == "empty"  # [start, stop): the stop is outside
    with pytest.raises(ValueError):
        window_label(rec, 10, 10)


def test_label_windows_covers_complete_windows():
    rec = make_record([(s, "N") for s in range(100, 10000, 300)])
    starts, labels = label_windows(rec, 1000, 500)
    assert list(starts) == list(range(0, 9001, 500)) and len(labels) == len(starts)
    assert set(labels) == {"normal"}
    with pytest.raises(ValueError):
        label_windows(rec, 0, 10)


def test_record_group_thresholds():
    assert record_group(100, 90) == "mostly_normal"
    assert record_group(100, 89) == "mixed"
    assert record_group(100, 30) == "mixed"
    assert record_group(100, 29) == "mostly_abnormal"
    assert record_group(0, 0) == "mostly_abnormal"


# ---------------------------------------------------------------- protocol
def stats_like_the_database():
    """44 usable records + 2 paced + 2 without MLII: the same sizes of groups as the real database (22 / 14 / 8)."""
    stats = {}
    for i in range(22):
        stats[f"{100 + i}"] = dict(channels=["MLII", "V1"], paced=False, n_beats=2000, n_normal=1950)
    for i in range(14):
        stats[f"{200 + i}"] = dict(channels=["MLII", "V1"], paced=False, n_beats=2000, n_normal=1400)
    for i in range(8):
        stats[f"{300 + i}"] = dict(channels=["MLII", "V1"], paced=False, n_beats=2000, n_normal=10)
    stats["400"] = dict(channels=["MLII", "V1"], paced=True, n_beats=2000, n_normal=100)
    stats["401"] = dict(channels=["MLII", "V1"], paced=True, n_beats=2000, n_normal=100)
    stats["402"] = dict(channels=["V5", "V2"], paced=False, n_beats=2000, n_normal=1900)
    stats["403"] = dict(channels=["V5", "V2"], paced=True, n_beats=2000, n_normal=100)
    return stats


def test_protocol_excludes_and_splits_by_record():
    stats = stats_like_the_database()
    p = build_protocol(stats)
    assert p["excluded"] == {"400": "paced beats", "401": "paced beats", "402": "no channel MLII", "403": "no channel MLII"}
    sizes = {k: len(v) for k, v in p["splits"].items()}
    assert sizes == {"train": 26, "val": 10, "test": 8}
    everything = [r for v in p["splits"].values() for r in v]
    assert len(everything) == len(set(everything)) == 44  # nobody twice, nobody lost
    assert not set(everything) & set(p["excluded"])
    for g in ("mostly_normal", "mixed", "mostly_abnormal"):  # every split has records of every group
        for split in p["splits"]:
            assert any(p["group_of"][r] == g for r in p["splits"][split]), (g, split)


def test_protocol_is_reproducible_and_depends_on_seed():
    stats = stats_like_the_database()
    assert build_protocol(stats, seed=1) == build_protocol(stats, seed=1)
    assert build_protocol(stats, seed=1)["splits"] != build_protocol(stats, seed=2)["splits"]


def test_protocol_validation():
    stats = stats_like_the_database()
    with pytest.raises(DatasetError, match="sum to 1"):
        build_protocol(stats, fractions={"train": 0.5, "val": 0.2, "test": 0.2})
    stats["500"] = dict(channels=["MLII"], paced=False, n_beats=0, n_normal=0)
    assert build_protocol(stats)["excluded"]["500"] == "no beat annotations"


def test_verify_protocol_detects_leaks():
    p = build_protocol(stats_like_the_database())
    verify_protocol(p)
    bad = json.loads(json.dumps(p))
    bad["splits"]["test"].append(bad["splits"]["train"][0])
    with pytest.raises(DatasetError, match="both"):
        verify_protocol(bad)
    bad = json.loads(json.dumps(p))
    bad["splits"]["val"].append("400")
    with pytest.raises(DatasetError, match="excluded"):
        verify_protocol(bad)
    bad = json.loads(json.dumps(p))
    bad["splits"]["val"].pop()
    with pytest.raises(DatasetError, match="not assigned"):
        verify_protocol(bad)


def test_protocol_roundtrip_and_errors(tmp_path):
    p = build_protocol(stats_like_the_database())
    path = tmp_path / "meta" / "protocol.json"
    save_protocol(p, path)
    assert load_protocol(path) == json.loads(json.dumps(p))
    with pytest.raises(DatasetError, match="not found"):
        load_protocol(tmp_path / "none.json")
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="valid JSON"):
        load_protocol(path)
    path.write_text(json.dumps({**p, "version": 99}), encoding="utf-8")
    with pytest.raises(DatasetError, match="version"):
        load_protocol(path)


# ---------------------------------------------------------------- matching and the evaluation script
def test_match_beats():
    pairs, missed, extra = match_beats([100, 200, 300], [102, 250, 301], 5)
    assert pairs == [(0, 0), (2, 2)] and missed == [1] and extra == [1]
    assert match_beats([], [5], 3) == ([], [], [0])
    assert match_beats([5], [], 3) == ([], [0], [])
    pairs, _, extra = match_beats([100], [98, 102], 5)  # one-to-one: the second detection is extra
    assert pairs == [(0, 0)] and extra == [1]


def test_evaluation_script_runs_on_small_records(mitdir, tmp_path):
    d, _ = mitdir
    stats = {"100": record_stats(d, "100")}
    protocol = build_protocol({**stats, **{f"x{i}": dict(stats["100"]) for i in range(2)}})
    # only record 100 exists on disk: evaluate it explicitly
    path = tmp_path / "p.json"
    save_protocol(protocol, path)
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_rpeaks_mitbih.py"), "--dir", str(d), "--protocol", str(path),
         "--splits", "train", "--records", "100", "--no-reference"],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "ours (streaming, causal)" in out.stdout and "100:" in out.stdout


def test_diagnosis_script_classifies_errors(mitdir, tmp_path):
    from importlib import util

    spec = util.spec_from_file_location("diagnose", ROOT / "scripts" / "diagnose_rpeaks_mitbih.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    truth = np.array([100, 500, 900, 1300, 1700])
    found = np.array([102, 540, 905, 1700, 2500])  # 540 is 40 samples after 500: outside tol=10, inside shift=60
    pairs, shifted, missed, extra = module.classify(truth, found, tol=10, shift=60)
    assert pairs == [(0, 0), (2, 2), (4, 3)]  # 1700 matches 1700
    assert shifted == [(1, 1)] and missed == [3] and extra == [4]


def test_diagnosis_script_runs(mitdir, tmp_path):
    d, _ = mitdir
    stats = record_stats(d, "100")
    protocol = build_protocol({"100": stats, "x1": dict(stats), "x2": dict(stats)})
    protocol["splits"] = {"train": ["100", "x1", "x2"], "val": [], "test": []}
    path = tmp_path / "p.json"
    save_protocol(protocol, path)
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "diagnose_rpeaks_mitbih.py"), "--dir", str(d), "--protocol", str(path),
         "--records", "100", "--out", str(tmp_path / "d.png")],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "record 100" in out.stdout and (tmp_path / "d.png").is_file()


@pytest.mark.parametrize("variants, count", [("first", 9), ("second", 5)])
def test_sweep_script_runs_end_to_end(mitdir, tmp_path, variants, count):
    d, _ = mitdir
    stats = record_stats(d, "100")
    protocol = build_protocol({"100": stats, "x1": dict(stats), "x2": dict(stats)})
    protocol["splits"] = {"train": ["100"], "val": [], "test": []}
    protocol["group_of"] = {"100": "mostly_normal"}
    protocol["excluded"] = {}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "sweep_rpeak_localization.py"), "--dir", str(d), "--protocol", str(path), "--workers", "1", "--variants", variants],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("== ") == count and "latency, ms: median" in out.stdout and "tolerance 150 ms" in out.stdout


@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory):
    from ecg_phase_ai.datasets import build_dataset

    out = tmp_path_factory.mktemp("syn") / "ds"
    build_dataset(load_config(), out, counts={"normal": 4, "mild": 2, "moderate": 2, "severe": 2, "noise_artifacts": 6},
                  duration_s=60.0, master_seed=3, csv=False, force=False, progress=None)
    return out


def test_measure_rpeak_quality_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    stats = record_stats(d, "100")
    protocol = build_protocol({"100": stats, "x1": dict(stats), "x2": dict(stats)})
    protocol["splits"] = {"train": ["100"], "val": [], "test": []}
    protocol["group_of"] = {"100": "mostly_normal"}
    protocol["excluded"] = {}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "measure_rpeak_quality.py"), "--dir", str(d), "--protocol", str(path),
         "--synthetic", str(synthetic_dir), "--splits", "train", "--workers", "1", "--grid"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== synthetic train" in out.stdout and "== MIT-BIH train (1 records" in out.stdout
    for name in ("rate_bpm", "rr_min_s", "longest_gap_s", "amp_ratio", "amp_mad_rel"):
        assert name in out.stdout
    assert "clean" in out.stdout and "normal" in out.stdout
    assert out.stdout.count("candidate thresholds") == 2 and "rr_min_s < t" in out.stdout and "longest_gap_s > t" in out.stdout


def test_measure_rpeak_quality_script_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "measure_rpeak_quality.py"), "--splits", "test"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def _one_record_protocol(d, tmp_path):
    stats = record_stats(d, "100")
    protocol = build_protocol({"100": stats, "x1": dict(stats), "x2": dict(stats)})
    protocol["splits"] = {"train": ["100"], "val": [], "test": []}
    protocol["group_of"] = {"100": "mostly_normal"}
    protocol["excluded"] = {}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    return path


def test_evaluate_quality_mitbih_script_runs_end_to_end(mitdir, tmp_path):
    d, _ = mitdir
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_quality_mitbih.py"), "--dir", str(d),
         "--protocol", str(_one_record_protocol(d, tmp_path)), "--splits", "train", "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== train (1 records" in out.stdout and "normal     blocks flagged" in out.stdout
    assert "pathology  blocks flagged" in out.stdout and "artifact   blocks flagged" in out.stdout and "false alarms" in out.stdout


def test_evaluate_quality_mitbih_grid(mitdir, tmp_path):
    d, _ = mitdir
    base = [sys.executable, str(ROOT / "scripts" / "evaluate_quality_mitbih.py"), "--dir", str(d),
            "--protocol", str(_one_record_protocol(d, tmp_path)), "--splits", "train", "--workers", "1"]
    grid = subprocess.run(base + ["--grid"], capture_output=True, text=True, timeout=300)
    assert grid.returncode == 0, grid.stderr
    assert "grid" in grid.stdout and "hf_mad >" in grid.stdout and "hf_qrs >" in grid.stdout and "run >" in grid.stdout and "sub_max_r <" in grid.stdout and "sub_min_r <" in grid.stdout


def test_extreme_run_separates_clipping_from_flat_baseline():
    from ecg_phase_ai.preprocessing import extreme_run

    rng = np.random.default_rng(0)
    t = np.arange(360) / 360.0
    ecg = np.sin(2 * np.pi * 3 * t) + 0.02 * rng.standard_normal(360)
    assert extreme_run(np.clip(ecg, -0.6, 0.6)) >= 20  # a rail: many identical samples in a row
    assert extreme_run(ecg) <= 2  # a smooth wave with noise touches its extreme at one sample
    qrs = np.exp(-(((np.arange(60) - 30) / 4.0) ** 2))
    baseline = np.round(np.concatenate((0.01 * rng.standard_normal(300), qrs)), 3)  # quantized, noisy baseline at the minimum, one peak
    assert extreme_run(baseline) < 5  # a flat but noisy baseline is not a rail


def test_evaluate_quality_mitbih_script_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_quality_mitbih.py"), "--splits", "test"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def test_diagnose_quality_mitbih_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "diagnose_quality_mitbih.py"), "--dir", str(d),
         "--protocol", str(_one_record_protocol(d, tmp_path)), "--synthetic", str(synthetic_dir), "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== MIT-BIH train" in out.stdout and "== synthetic train records" in out.stdout
    assert "scale/R" in out.stdout and "skipped" not in out.stdout.split("== synthetic")[0].splitlines()[-1]
    assert any(line.lstrip().startswith("100 ") for line in out.stdout.splitlines())


def test_diagnose_quality_mitbih_plot(mitdir, tmp_path):
    d, _ = mitdir
    plots = tmp_path / "plots"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "diagnose_quality_mitbih.py"), "--dir", str(d),
         "--protocol", str(_one_record_protocol(d, tmp_path)), "--plot", str(plots), "--records", "100", "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert (plots / "quality_100.png").is_file() or "no clean blocks" in out.stdout


def test_evaluate_gaps_mitbih_script(mitdir, tmp_path):
    d, _ = mitdir
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_gaps_mitbih.py"), "--dir", str(d),
         "--protocol", str(_one_record_protocol(d, tmp_path)), "--splits", "train", "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== train (1 records" in out.stdout and "closed gaps" in out.stdout
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_gaps_mitbih.py"), "--splits", "test"],
                         capture_output=True, text=True, timeout=60)
    assert bad.returncode != 0 and "invalid choice" in bad.stderr


def test_diagnose_quality_mitbih_script_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "diagnose_quality_mitbih.py"), "--splits", "test"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def _test_split_protocol(d, tmp_path):
    protocol = json.loads(_one_record_protocol(d, tmp_path).read_text(encoding="utf-8"))
    protocol["splits"] = {"train": [], "val": [], "test": ["100"]}
    path = tmp_path / "p_test.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    return path


def test_evaluate_test_once_runs_once_and_refuses_a_second_time(mitdir, tmp_path):
    d, _ = mitdir
    protocol = _test_split_protocol(d, tmp_path)
    report, marker = tmp_path / "r" / "report.txt", tmp_path / "m" / "done.json"

    def run(*extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate_test_once.py"), "--dir", str(d), "--protocol", str(protocol),
             "--config-dir", str(ROOT / "configs"), "--report", str(report), "--marker", str(marker), "--workers", "1", *extra],
            capture_output=True, text=True, timeout=600,
        )

    first = run()
    assert first.returncode == 0, first.stderr
    assert "TEST evaluation, 1 records: 100" in first.stdout and "closed gaps" in first.stdout and "normal     blocks flagged" in first.stdout
    assert report.read_text(encoding="utf-8").startswith("TEST evaluation")
    info = json.loads(marker.read_text(encoding="utf-8"))
    assert info["records"] == ["100"] and info["reruns"] == [] and len(info["protocol"]) == 64
    assert "preprocessing.yaml" in info["configs"]

    report.write_text("kept", encoding="utf-8")
    second = run()
    assert second.returncode == 2 and "refused" in second.stderr
    assert report.read_text(encoding="utf-8") == "kept"  # a refused run changes nothing

    forced = run("--force")
    assert forced.returncode == 0, forced.stderr
    assert len(json.loads(marker.read_text(encoding="utf-8"))["reruns"]) == 1


def test_evaluate_test_once_failed_start_does_not_use_up_the_test_split(mitdir, tmp_path):
    d, _ = mitdir
    marker = tmp_path / "done.json"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_test_once.py"), "--dir", str(d), "--protocol", str(tmp_path / "missing.json"),
         "--report", str(tmp_path / "r.txt"), "--marker", str(marker)],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 1 and not marker.exists()


@pytest.fixture(scope="module")
def dir212(tmp_path_factory):
    """A small record in the real MIT-BIH layout: format 212, two channels, 200 adu/mV, baseline 1024."""
    d = tmp_path_factory.mktemp("f212")
    cfg = load_config()
    sim = generate_normal_ecg(cfg, 20.0, heart_rate_bpm=70.0, seed=3)
    sig = np.column_stack([sim.signal * 0.5, sim.signal * 0.3 - 0.1])
    wfdb.wrsamp("300", fs=360, units=["mV", "mV"], sig_name=["MLII", "V1"], p_signal=sig, fmt=["212", "212"],
                adc_gain=[200.0, 200.0], baseline=[1024, 1024], write_dir=str(d))
    wfdb.wrann("300", "atr", sim.r_samples, np.array(["N"] * len(sim.r_samples)), write_dir=str(d))
    return d


def test_decode_212_equals_wfdb(dir212):
    from ecg_phase_ai.datasets.mitbih import decode_212

    for ch in ("MLII", "V1"):
        ref = wfdb.rdrecord(str(dir212 / "300"), channel_names=[ch]).p_signal[:, 0]
        assert np.array_equal(decode_212(str(dir212 / "300"), ch), ref)


def test_load_record_falls_back_to_decoder_on_the_wfdb_bug(dir212, monkeypatch):
    normal = load_mitbih_record(dir212, "300")

    def broken(*args, **kwargs):
        raise ValueError("operands could not be broadcast together with shapes (243030,) (243029,)")

    monkeypatch.setattr(wfdb, "rdrecord", broken)
    fallback = load_mitbih_record(dir212, "300")
    assert np.array_equal(fallback.signal, normal.signal) and fallback.n_samples == normal.n_samples
    assert np.array_equal(fallback.beat_samples, normal.beat_samples)

    def other(*args, **kwargs):
        raise ValueError("something else")

    monkeypatch.setattr(wfdb, "rdrecord", other)
    with pytest.raises(DatasetError, match="could not be read"):
        load_mitbih_record(dir212, "300")


def test_decode_212_refuses_other_layouts(mitdir):
    from ecg_phase_ai.datasets.mitbih import decode_212

    d, _ = mitdir  # format 16
    with pytest.raises(DatasetError, match="expected two signals of format 212"):
        decode_212(str(d / "100"), "MLII")


def test_check_dat_decoder_script(dir212):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_dat_decoder.py"), "--dir", str(dir212)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr + out.stdout
    assert "channels identical to wfdb: 2; worst |difference|: 0.0" in out.stdout


def test_inspect_mitbih_detects_a_cut_off_dat_file(dir212, tmp_path):
    import shutil

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import inspect_mitbih as im
    finally:
        sys.path.pop(0)
    for ext in ("hea", "dat", "atr"):
        shutil.copy(dir212 / f"300.{ext}", tmp_path / f"300.{ext}")
    assert im.dat_is_complete(tmp_path, "300")
    dat = tmp_path / "300.dat"
    dat.write_bytes(dat.read_bytes()[: dat.stat().st_size // 3])  # a download that stopped half-way
    assert not im.dat_is_complete(tmp_path, "300")


def test_evaluate_hilbert_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_hilbert.py"), "--dir", str(d), "--protocol", str(_one_record_protocol(d, tmp_path)),
         "--synthetic", str(synthetic_dir), "--splits", "train", "--lengths", "51", "201", "--workers", "1", "--max-amp", "0.5", "--max-phase", "1.0"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== synthetic train" in out.stdout and "== MIT-BIH train (1 records" in out.stdout
    for name in ("P", "QRS", "ST", "T", "all"):
        assert f"{name:>8} " in out.stdout
    assert "lengths that meet them:" in out.stdout and "delay ms" in out.stdout


def test_evaluate_hilbert_longer_filter_is_more_accurate_in_the_qrs(synthetic_dir):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import evaluate_hilbert as eh
    finally:
        sys.path.pop(0)
    from ecg_phase_ai.datasets import load_record, load_splits

    cfg = load_config()
    results = []
    for rid in load_splits(synthetic_dir)["train"]:
        rec = load_record(synthetic_dir, rid)
        if rec.kind in eh.SYNTHETIC_KINDS:
            results.append(eh.measure(rec.signal, rec.fs, rec.r_samples, [51, 201], "hamming", 0.1, cfg))
    table = eh.collect(results)
    assert eh.q95(table[(201, "QRS")][0]) < eh.q95(table[(51, "QRS")][0])  # amplitude error shrinks with the length
    assert table[(51, "all")][3] > 0 and all(len(table[(51, name)][2]) > 0 for name in eh.NAMES)


def test_evaluate_hilbert_script_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_hilbert.py"), "--splits", "test"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def test_evaluate_hilbert_verdict_judges_phase_in_qrs_only(capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import evaluate_hilbert as eh
    finally:
        sys.path.pop(0)

    def table(phase_p, phase_qrs, amp_t):
        small, n = np.full(100, 0.01), 100
        row = lambda amp, phase: (amp, small, phase, n)  # noqa: E731
        return {(101, "P"): row(small, np.full(100, phase_p)), (101, "QRS"): row(small, np.full(100, phase_qrs)),
                (101, "ST"): row(small, small), (101, "T"): row(np.full(100, amp_t), small), (101, "all"): row(small, small)}

    eh.show("t", table(phase_p=1.0, phase_qrs=0.05, amp_t=0.05), [101], 360.0, 0.10, 0.20)
    assert "lengths that meet them: [101]" in capsys.readouterr().out  # a large phase error in P does not matter
    eh.show("t", table(phase_p=0.01, phase_qrs=0.5, amp_t=0.05), [101], 360.0, 0.10, 0.20)
    assert "lengths that meet them: none" in capsys.readouterr().out  # but one in the QRS does
    eh.show("t", table(phase_p=0.01, phase_qrs=0.05, amp_t=0.5), [101], 360.0, 0.10, 0.20)
    assert "lengths that meet them: none" in capsys.readouterr().out  # and an amplitude error in the T wave


def test_evaluate_phase_variants_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_phase_variants.py"), "--dir", str(d), "--protocol", str(_one_record_protocol(d, tmp_path)),
         "--synthetic", str(synthetic_dir), "--splits", "train", "--bands", "5-15", "3-20", "--workers", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "== synthetic train" in out.stdout and "== MIT-BIH train (1 records" in out.stdout
    for text in ("V1", "V2 5-15", "V2 3-20", "defined", "stable p50", "V3 (cycle phase;"):
        assert text in out.stdout, text


def test_evaluate_phase_variants_has_no_test_split_and_bad_band_is_an_error():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_phase_variants.py"), "--splits", "test"], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_phase_variants.py"), "--no-mitbih", "--bands", "20-5"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 1 and "error:" in out.stderr


def test_build_phase_features_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    out_dir = tmp_path / "feat"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_phase_features.py"), "--dir", str(d), "--protocol", str(_one_record_protocol(d, tmp_path)),
         "--synthetic", str(synthetic_dir), "--splits", "train", "--out", str(out_dir), "--workers", "1"],
        capture_output=True, text=True, timeout=600,
    )
    assert out.returncode == 0, out.stderr
    assert "== synthetic train" in out.stdout and "== MIT-BIH train (1 records" in out.stdout and "V1:" in out.stdout and "V2:" in out.stdout
    assert "ready_at - complete_at" in out.stdout
    assert list(out_dir.glob("*_phase.npz")) and list(out_dir.glob("mitbih_*_phase.json"))


def test_build_phase_features_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_phase_features.py"), "--splits", "test"], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def test_diagnose_phase_features_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    d, _ = mitdir
    out_dir = tmp_path / "feat"
    protocol = _one_record_protocol(d, tmp_path)
    build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_phase_features.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
         "--out", str(out_dir), "--workers", "1"], capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "diagnose_phase_features.py"), "--protocol", str(protocol), "--features", str(out_dir), "--splits", "train", "--dir", str(d)],
        capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    print(out.stdout)
    assert "== MIT-BIH train" in out.stdout and "V1:" in out.stdout and "V2:" in out.stdout and "dphi_qrs not defined in" in out.stdout
    assert "by beat type" in out.stdout and "where the QRS window fails" in out.stdout


def test_diagnose_phase_features_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "diagnose_phase_features.py"), "--splits", "test"], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def test_diagnose_phase_window_validity_agrees_with_stored_features(mitdir):
    """The offset analysis re-runs the phase chain: its window mask must give exactly the stored `dphi_qrs` defined flags, also with a dead stretch."""
    import importlib.util

    from ecg_phase_ai.pipeline import extract_record_features

    spec = importlib.util.spec_from_file_location("diagnose_phase_features", ROOT / "scripts" / "diagnose_phase_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, sim = mitdir
    cfg = load_config()
    x = sim.signal.astype(np.float64).copy()
    x[int(20 * FS) : int(24 * FS)] *= 0.02  # a quiet stretch (no R is found there; the window mask must still say "below threshold")
    table, meta = extract_record_features(cfg, FS, x)
    for v in ("v1", "v2"):
        rows, w = mod.window_validity(cfg, meta, x, v, table.r_sample)
        col = mod.COL["dphi_qrs"]
        checked = 0
        for i, row in enumerate(rows):
            if row is None or not table.covered[v][i]:
                continue
            assert bool(row[0].all()) == bool(table.defined[v][i][col])
            checked += 1
        assert checked > 20 and w == 14
        dead, _ = mod.window_validity(cfg, meta, x, v, np.array([int(21 * FS)]))  # an R position inside the quiet stretch
        assert dead[0] is not None and not dead[0][0].any() and dead[0][1].max() < cfg.phase.mask_min_amplitude


def test_build_cycle_sets_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    from ecg_phase_ai.datasets import load_splits
    from ecg_phase_ai.features import LABEL_NORMAL, load_cycle_set, normal_train_mask

    d, _ = mitdir
    protocol = _one_record_protocol(d, tmp_path)
    feats, sets = tmp_path / "feat", tmp_path / "sets"
    build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_phase_features.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
         "--synthetic", str(synthetic_dir), "--out", str(feats), "--workers", "1"], capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_cycle_sets.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
         "--synthetic", str(synthetic_dir), "--features", str(feats), "--out", str(sets), "--workers", "1"], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert "== MIT-BIH train" in out.stdout and "== synthetic train" in out.stdout and "window labels:" in out.stdout
    assert "clean normal cycles for training" in out.stdout and "were not found" not in out.stdout
    cs = load_cycle_set(sets, "mitbih_100")
    assert cs.source == "mitbih" and cs.window_n == 252 and cs.window_ok.sum() > 20
    assert (cs.label == LABEL_NORMAL).any() and normal_train_mask(cs, "v1").sum() > 10
    assert set(cs.symbol[cs.window_ok]) <= {"", "N", "V", "L"}  # the record has N, one V and one L beat
    syn = load_splits(synthetic_dir)["train"][0]
    assert load_cycle_set(sets, syn).source == "synthetic"


def test_build_cycle_sets_computes_missing_features_and_skips_stale_ones(mitdir, tmp_path):
    import json

    d, _ = mitdir
    protocol = _one_record_protocol(d, tmp_path)
    cmd = [sys.executable, str(ROOT / "scripts" / "build_cycle_sets.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
           "--workers", "1", "--features", str(tmp_path / "nofeat"), "--out", str(tmp_path / "sets")]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert "were not found for 1 records and were computed" in out.stdout
    feats = tmp_path / "stale"
    feats.mkdir()
    build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_phase_features.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
         "--workers", "1", "--out", str(feats)], capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    meta_path = feats / "mitbih_100_phase.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["hilbert_length"] = 101
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    cmd[cmd.index("--features") + 1] = str(feats)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 and "skipped mitbih_100" in out.stdout and "hilbert_length" in out.stdout


def test_build_cycle_sets_has_no_test_split():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_cycle_sets.py"), "--splits", "test"], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "invalid choice" in out.stderr


def _trainable_sets(mitdir, synthetic_dir, tmp_path):
    """Cycle sets and a protocol for the training scripts: the one MIT-BIH record is used as val as well (only to run the scripts)."""
    import json as _json
    import shutil

    from ecg_phase_ai.datasets import load_splits

    d, _ = mitdir
    protocol = _one_record_protocol(d, tmp_path)
    data = _json.loads(protocol.read_text(encoding="utf-8"))
    feats, sets = tmp_path / "feat", tmp_path / "sets"
    build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_cycle_sets.py"), "--dir", str(d), "--protocol", str(protocol), "--splits", "train",
         "--synthetic", str(synthetic_dir), "--features", str(feats), "--out", str(sets), "--workers", "1"], capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    for ext in ("npz", "json"):
        shutil.copy(sets / f"mitbih_100_cycles.{ext}", sets / f"mitbih_x1_cycles.{ext}")
    syn = load_splits(synthetic_dir)
    for rid in syn["val"]:
        for ext in ("npz", "json"):
            if not (sets / f"{rid}_cycles.{ext}").exists():
                shutil.copy(sets / f"{syn['train'][0]}_cycles.{ext}", sets / f"{rid}_cycles.{ext}")
    data["splits"] = {"train": ["100"], "val": ["x1"], "test": ["x2"]}
    data["group_of"] = {"100": "mostly_normal", "x1": "mostly_normal", "x2": "mostly_normal"}
    protocol.write_text(_json.dumps(data), encoding="utf-8")
    return protocol, sets


def test_train_baselines_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    models = tmp_path / "models"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_baselines.py"), "--protocol", str(protocol), "--synthetic", str(synthetic_dir),
         "--cycles", str(sets), "--out", str(models)], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert "== branch synthetic" in out.stdout and "== branch mitbih" in out.stdout and "iforest_c_v2" in out.stdout and "rule" in out.stdout
    assert (models / "mitbih_pca_a.joblib").exists() and (models / "synthetic_iforest_b_v1.json").exists() and (models / "mitbih_rule.joblib").exists()


def test_train_autoencoder_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    models = tmp_path / "ae"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_autoencoder.py"), "--protocol", str(protocol), "--synthetic", str(synthetic_dir),
         "--cycles", str(sets), "--out", str(models), "--epochs", "3", "--device", "cpu"], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert "== branch synthetic" in out.stdout and "== branch mitbih" in out.stdout and "dense_ae_c_v1" in out.stdout and "device: cpu; seeds [42]" in out.stdout
    assert (models / "mitbih_dense_ae_a.pt").exists() and (models / "synthetic_dense_ae_b_v1.json").exists()


def test_train_autoencoder_script_conv_with_several_seeds(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    models = tmp_path / "ae"
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_autoencoder.py"), "--protocol", str(protocol), "--synthetic", str(synthetic_dir),
         "--cycles", str(sets), "--out", str(models), "--epochs", "2", "--device", "cpu", "--arch", "conv", "--seeds", "1", "2", "--branches", "mitbih"],
        capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert "conv autoencoder" in out.stdout and "conv_ae_c_v1" in out.stdout and "over 2 seeds, mean (min-max)" in out.stdout and "device: cpu; seeds [1, 2]" in out.stdout
    assert "conv_ae_b" not in out.stdout
    assert (models / "mitbih_conv_ae_a_s1.pt").exists() and (models / "mitbih_conv_ae_c_v1_s2.json").exists()
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_autoencoder.py"), "--protocol", str(protocol), "--cycles", str(sets), "--arch", "conv",
                          "--inputs", "b", "--branches", "mitbih"], capture_output=True, text=True, timeout=300)
    assert bad.returncode != 0 and "needs the ECG window" in bad.stderr


def test_evaluate_thresholds_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    base, ae = tmp_path / "base", tmp_path / "ae"
    common = ["--protocol", str(protocol), "--synthetic", str(synthetic_dir), "--cycles", str(sets)]
    for cmd in ([ "train_baselines.py", "--out", str(base)],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu"],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--arch", "conv"]):
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *common, *cmd[1:]], capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, run.stderr
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_thresholds.py"), *common, "--baselines", str(base), "--autoencoders", str(ae), "--save"],
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    import json as _json
    saved = _json.loads((ae / "mitbih_conv_ae_c_v1.json").read_text(encoding="utf-8")) if (ae / "mitbih_conv_ae_c_v1.json").exists() else _json.loads((ae / "mitbih_conv_ae_c_v1_s42.json").read_text(encoding="utf-8"))
    assert saved["thresholds"]["selected_method"] is None and set(saved["thresholds"]["values"]) >= {"fixed", "pct", "mean+3sd", "best-F1"}
    assert saved["thresholds"]["source"]["branch"] == "mitbih"
    assert _json.loads((base / "synthetic_pca_a.json").read_text(encoding="utf-8"))["thresholds"]["values"]
    assert "== branch synthetic: thresholds from the synthetic val records" in out.stdout and "== branch mitbih: thresholds from the MIT-BIH val records" in out.stdout
    for word in ("pca_a", "pca_c_v1", "dense_ae_a", "conv_ae_c_v1", "best-F1", "adaptive", "mean+3sd", "on MIT-BIH val*", "on synthetic val*"):
        assert word in out.stdout
    assert "no saved model found" not in out.stdout


def test_evaluate_inputs_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    import json as _json

    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    base, ae, out_dir = tmp_path / "base", tmp_path / "ae", tmp_path / "exp3"
    common = ["--protocol", str(protocol), "--synthetic", str(synthetic_dir), "--cycles", str(sets)]
    for cmd in (["train_baselines.py", "--out", str(base)],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--seeds", "42", "43"],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--arch", "conv", "--seeds", "42", "43"]):
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *common, *cmd[1:]], capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, run.stderr
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_inputs.py"), *common, "--baselines", str(base), "--autoencoders", str(ae),
                          "--seeds", "42", "43", "--out", str(out_dir), "--bootstrap-n", "50"], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    for word in ("== branch mitbih", "== branch synthetic", "dense_ae", "conv_ae", "pca", "c_v1 - a", "-> "):
        assert word in out.stdout
    assert any(w in out.stdout for w in ("gain shown", "loss shown", "not shown"))
    res = _json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert res["split"] == "val" and res["seeds_rule"]["agreement"] == 0.8 and res["evaluation_config"]["bootstrap_n"] == 50
    assert "evaluating dense_ae on MIT-BIH val" in out.stderr
    fam = res["results"]["mitbih"]["MIT-BIH val"]["dense_ae"]
    assert set(fam["inputs"]) >= {"a", "b_v1", "c_v1"} and set(fam["inputs"]["a"]["seeds"]) == {"42", "43"}
    assert "c_v1 - a" in fam["comparisons"] and fam["comparisons"]["c_v1 - a"]["verdict"]["roc_auc"]["n_seeds"] == 2
    assert (out_dir / "inputs.csv").read_text(encoding="utf-8").startswith("branch,evaluated_on,family,input,seed")
    assert (out_dir / "comparisons.csv").exists()


def test_select_threshold_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    import json as _json

    import shutil

    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    for ext in ("npz", "json"):  # leave one record out needs two val records: a second copy of the same small record
        shutil.copy(sets / f"mitbih_100_cycles.{ext}", sets / f"mitbih_x3_cycles.{ext}")
    meta = _json.loads(protocol.read_text(encoding="utf-8"))
    meta["splits"]["val"] = ["x1", "x3"]
    meta["group_of"]["x3"] = "mostly_normal"
    protocol.write_text(_json.dumps(meta), encoding="utf-8")
    base, ae, out_dir = tmp_path / "base", tmp_path / "ae", tmp_path / "sel"
    common = ["--protocol", str(protocol), "--synthetic", str(synthetic_dir), "--cycles", str(sets)]
    for cmd in (["train_baselines.py", "--out", str(base)],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--seeds", "42", "43"],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--arch", "conv", "--seeds", "42", "43"]):
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *common, *cmd[1:]], capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, run.stderr
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "select_threshold.py"), *common, "--baselines", str(base), "--autoencoders", str(ae),
                          "--seeds", "42", "43", "--out", str(out_dir), "--save"], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    for word in ("== branch mitbih", "== branch synthetic", "-> selected:", "best-F1", "label-free", "saved into"):
        assert word in out.stdout
    res = _json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert res["split"] == "val" and res["rule"]["fpr_cap"] == 0.03 and set(res["results"]) == {"mitbih", "synthetic"}
    assert (out_dir / "summary.csv").read_text(encoding="utf-8").startswith("branch,family,input,seed,method")
    saved = _json.loads((ae / "mitbih_dense_ae_a_s42.json").read_text(encoding="utf-8"))["thresholds"]
    assert set(saved["values"]) >= {"fixed", "pct", "mean+3sd", "best-F1"} and saved["source"]["step"] == "6.4"
    assert saved["selected_method"] == res["results"]["mitbih"]["selection"]["selected"] and saved["selection"]["rule"] == "TD-48"


def test_evaluate_transfer_script_runs_end_to_end(mitdir, synthetic_dir, tmp_path):
    pytest.importorskip("torch")
    import json as _json
    import shutil

    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    for ext in ("npz", "json"):
        shutil.copy(sets / f"mitbih_100_cycles.{ext}", sets / f"mitbih_x3_cycles.{ext}")
    meta = _json.loads(protocol.read_text(encoding="utf-8"))
    meta["splits"]["val"] = ["x1", "x3"]
    meta["group_of"]["x3"] = "mostly_normal"
    protocol.write_text(_json.dumps(meta), encoding="utf-8")
    base, ae, out_dir = tmp_path / "base", tmp_path / "ae", tmp_path / "tr"
    common = ["--protocol", str(protocol), "--synthetic", str(synthetic_dir), "--cycles", str(sets)]
    for cmd in (["train_baselines.py", "--out", str(base)],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--seeds", "42", "43"],
                ["train_autoencoder.py", "--out", str(ae), "--epochs", "2", "--device", "cpu", "--arch", "conv", "--seeds", "42", "43"]):
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *common, *cmd[1:]], capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, run.stderr
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_transfer.py"), *common, "--baselines", str(base), "--autoencoders", str(ae),
                          "--seeds", "42", "43", "--n-cal", "5", "--bootstrap-n", "50", "--out", str(out_dir)], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    for word in ("== calibration of 5 cycles", "T0", "T1", "T2", "R1", "T2-T1", "T1-R1", "admitted"):
        assert word in out.stdout
    assert "dense_ae a seed 42" in out.stderr
    res = _json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert res["split"] == "mitbih val" and res["n_cal"] == [5] and any(c["family"] == "conv_ae" for c in res["cells"])
    assert (out_dir / "comparisons.csv").read_text(encoding="utf-8").startswith("family,input,n_cal,comparison,metric")


def test_evaluate_thresholds_says_when_models_are_missing(mitdir, synthetic_dir, tmp_path):
    protocol, sets = _trainable_sets(mitdir, synthetic_dir, tmp_path)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_thresholds.py"), "--protocol", str(protocol), "--cycles", str(sets),
                          "--baselines", str(tmp_path / "none"), "--autoencoders", str(tmp_path / "none"), "--branches", "mitbih"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "no saved model found" in out.stdout


def test_train_autoencoder_needs_synthetic_for_that_branch(mitdir, tmp_path):
    pytest.importorskip("torch")
    d, _ = mitdir
    protocol = _one_record_protocol(d, tmp_path)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_autoencoder.py"), "--branches", "synthetic", "--protocol", str(protocol),
                          "--cycles", str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert out.returncode != 0 and "needs --synthetic" in out.stderr


def test_train_baselines_needs_synthetic_for_that_branch(mitdir, tmp_path):
    d, _ = mitdir
    protocol = _one_record_protocol(d, tmp_path)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_baselines.py"), "--branches", "synthetic", "--protocol", str(protocol),
                          "--cycles", str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "needs --synthetic" in out.stderr
