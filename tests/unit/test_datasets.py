"""Step 2.5: synthetic datasets on disk, splits by record, reproducibility."""

import json
import shutil

import numpy as np
import pytest

from ecg_phase_ai.config import DATASET_KINDS, load_config
from ecg_phase_ai.datasets import (
    SPLITS,
    DatasetError,
    assign_splits,
    build_dataset,
    load_manifest,
    load_record,
    load_splits,
    read_csv_record,
    signal_sha256,
    split_counts,
    verify_dataset,
)
from ecg_phase_ai.generator import GeneratorError, generate_record, record_seed

COUNTS = {"normal": 6, "mild": 3, "moderate": 3, "severe": 3, "noise_artifacts": 3}
DURATION = 120.0


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return load_config(tmp_path_factory.mktemp("empty"))


@pytest.fixture(scope="module")
def dataset(cfg, tmp_path_factory):
    path = tmp_path_factory.mktemp("ds") / "data"
    manifest = build_dataset(cfg, path, counts=COUNTS, duration_s=DURATION, csv=True)
    return path, manifest


def all_ids(manifest):
    return [rid for kind in DATASET_KINDS for rid in manifest["sets"][kind]["record_ids"]]


# ---------- manifest and verification ----------

def test_manifest_describes_the_dataset(dataset, cfg):
    path, manifest = dataset
    assert manifest == load_manifest(path)
    assert manifest["n_records"] == sum(COUNTS.values())
    assert {k: v["n_records"] for k, v in manifest["sets"].items()} == COUNTS
    assert manifest["fs"] == 360.0 and manifest["duration_s"] == DURATION
    assert {"signal", "generator", "anomalies", "artifacts", "dataset"} <= set(manifest["config"])
    assert {"python", "numpy", "scipy"} <= set(manifest["versions"])
    assert verify_dataset(path) == []


def test_verification_detects_damage(dataset, tmp_path):
    path, manifest = dataset
    victim = manifest["sets"]["normal"]["record_ids"][0]

    broken = tmp_path / "bad_signal"
    shutil.copytree(path, broken)
    with np.load(broken / "records" / f"{victim}.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["signal"][100] += 0.5
    np.savez_compressed(broken / "records" / f"{victim}.npz", **arrays)
    assert any("checksum" in p for p in verify_dataset(broken))

    missing = tmp_path / "missing_record"
    shutil.copytree(path, missing)
    (missing / "records" / f"{victim}.npz").unlink()
    assert any("not found" in p for p in verify_dataset(missing))

    duplicated = tmp_path / "dup_split"
    shutil.copytree(path, duplicated)
    splits = load_splits(duplicated)
    splits["val"].append(splits["train"][0])
    (duplicated / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    assert any("more than one split" in p for p in verify_dataset(duplicated))

    unfinished = tmp_path / "unfinished"
    shutil.copytree(path, unfinished)
    (unfinished / "dataset.json").unlink()
    assert any("dataset.json" in p for p in verify_dataset(unfinished))


# ---------- no leakage between splits (SRS 5.4) ----------

def test_splits_are_made_by_record(dataset):
    path, manifest = dataset
    splits = load_splits(path)
    ids = all_ids(manifest)
    parts = [set(splits[name]) for name in SPLITS]
    assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
    assert sorted(set().union(*parts)) == sorted(ids)
    for kind in DATASET_KINDS:  # every kind is present in every split
        for part in parts:
            assert part & set(manifest["sets"][kind]["record_ids"])


def test_every_record_is_a_different_virtual_patient(dataset):
    path, manifest = dataset
    records = [load_record(path, rid) for rid in all_ids(manifest)]
    seeds = [r.metadata["seed"] for r in records]
    rates = [r.metadata["profile"]["heart_rate_bpm"] for r in records]
    assert len(set(seeds)) == len(seeds)
    assert len(set(rates)) == len(rates)
    assert len({r.metadata["signal_sha256"] for r in records}) == len(records)


def test_split_counts_helper():
    for n in range(0, 40):
        counts = split_counts(n, {"train": 0.6, "val": 0.2, "test": 0.2})
        assert sum(counts.values()) == n
        if n >= 3:
            assert all(v >= 1 for v in counts.values())
    assert split_counts(10, {"train": 0.6, "val": 0.2, "test": 0.2}) == {"train": 6, "val": 2, "test": 2}
    assert split_counts(5, {"train": 1.0, "val": 0.0, "test": 0.0}) == {"train": 5, "val": 0, "test": 0}


def test_assignment_is_reproducible_and_depends_on_seed():
    ids = {kind: [f"{kind}-{i:04d}" for i in range(12)] for kind in DATASET_KINDS}
    fractions = {"train": 0.6, "val": 0.2, "test": 0.2}
    assert assign_splits(ids, fractions, 1) == assign_splits(ids, fractions, 1)
    assert assign_splits(ids, fractions, 1) != assign_splits(ids, fractions, 2)


# ---------- reproducibility ----------

def test_same_seed_gives_the_same_dataset(dataset, cfg, tmp_path):
    path, manifest = dataset
    other = tmp_path / "again"
    build_dataset(cfg, other, counts=COUNTS, duration_s=DURATION)
    assert load_splits(other) == load_splits(path)
    for rid in all_ids(manifest):
        a, b = load_record(path, rid), load_record(other, rid)
        assert a.metadata["signal_sha256"] == b.metadata["signal_sha256"]
        assert a.metadata["events"] == b.metadata["events"]


def test_different_master_seed_gives_different_records(dataset, cfg, tmp_path):
    path, _ = dataset
    other = tmp_path / "other"
    build_dataset(cfg, other, counts=COUNTS, duration_s=DURATION, master_seed=7)
    a, b = load_record(path, "severe-0000"), load_record(other, "severe-0000")
    assert a.metadata["signal_sha256"] != b.metadata["signal_sha256"]


def test_a_record_is_regenerated_alone(dataset, cfg):
    path, _ = dataset
    stored = load_record(path, "severe-0002")
    alone = generate_record(cfg, "severe", 2, duration_s=DURATION)
    assert np.array_equal(alone.annotated.signal.astype(np.float32), stored.signal)
    assert alone.seed == stored.metadata["seed"]


def test_record_seeds_are_unique_and_independent_of_the_dataset_size():
    seeds = {(kind, i): record_seed(42, kind, i) for kind in DATASET_KINDS for i in range(200)}
    assert len(set(seeds.values())) == len(seeds)
    assert record_seed(42, "mild", 5) == seeds[("mild", 5)]
    assert record_seed(43, "mild", 5) != seeds[("mild", 5)]
    with pytest.raises(GeneratorError):
        record_seed(42, "unknown", 0)


# ---------- files round trip ----------

def test_record_round_trip(dataset, cfg):
    path, _ = dataset
    for kind, index in (("normal", 1), ("moderate", 0), ("noise_artifacts", 2)):
        source = generate_record(cfg, kind, index, duration_s=DURATION)
        loaded = load_record(path, source.record_id)
        a = source.annotated
        assert loaded.signal.dtype == np.float32
        assert np.array_equal(loaded.signal, a.signal.astype(np.float32))
        assert np.array_equal(loaded.labels.kind, a.labels.kind)
        assert np.array_equal(loaded.labels.anomaly_type, a.labels.anomaly_type)
        assert np.array_equal(loaded.labels.severity, a.labels.severity)
        assert np.array_equal(loaded.labels.event_id, a.labels.event_id)
        assert np.array_equal(loaded.r_samples, a.simulation.r_samples)
        assert loaded.events == a.events
        assert loaded.metadata["n_events"] == len(loaded.events)
        assert loaded.metadata["signal_sha256"] == signal_sha256(loaded.signal)
        assert loaded.fs == 360.0 and len(loaded.signal) == int(DURATION * 360)


def test_csv_matches_the_npz(dataset):
    path, manifest = dataset
    rid = manifest["sets"]["mild"]["record_ids"][0]
    record = load_record(path, rid)
    table = read_csv_record(path / "records" / f"{rid}.csv")
    assert np.allclose(table["signal"], record.signal, rtol=1e-6, atol=1e-6)
    assert np.allclose(table["time_s"], np.arange(len(record.signal)) / record.fs, atol=1e-6)
    assert np.array_equal(table["kind"], record.labels.kind)
    assert np.array_equal(table["anomaly_type"], record.labels.anomaly_type)
    assert np.array_equal(table["severity"], record.labels.severity)
    assert np.array_equal(table["event_id"], record.labels.event_id)


# ---------- what every kind contains ----------

def test_kinds_contain_what_they_promise(dataset, cfg):
    path, manifest = dataset
    ranges = cfg.dataset.profile
    for kind in DATASET_KINDS:
        for rid in manifest["sets"][kind]["record_ids"]:
            record = load_record(path, rid)
            assert record.kind == kind and record.metadata["synthetic"] is True
            for name, (low, high) in ranges.items():
                value = record.metadata["profile"][name] if name != "background_noise_rms" else record.metadata["background_noise_rms"]
                assert low <= value <= high, (rid, name)
            if kind == "normal":
                assert record.events == () and not record.labels.kind.any()
                assert record.metadata["severity"] is None
            elif kind == "noise_artifacts":
                assert 1 <= len(record.events) <= 5
                assert all(e.kind == "artifact" for e in record.events)
                assert (record.labels.kind != 1).all()  # no pathology label
            else:
                assert 1 <= len(record.events) <= 4
                assert all(e.kind == "pathology" and e.severity == kind and e.is_injected for e in record.events)


def test_too_many_events_are_reduced_and_logged(tmp_path):
    config = load_config(tmp_path, overrides={"dataset": {"events_per_record": [4, 4]}})
    reduced = 0
    for index in range(5):
        record = generate_record(config, "severe", index, duration_s=100.0)
        assert record.n_events_requested == 4
        assert 1 <= len(record.annotated.events) <= 4
        reduced += len(record.annotated.events) < 4
    assert reduced >= 1  # a 100 s record cannot always hold four events; the log shows what was really injected


# ---------- errors ----------

def test_existing_directory_needs_force(cfg, tmp_path):
    target = tmp_path / "ds"
    build_dataset(cfg, target, counts={k: 0 for k in DATASET_KINDS} | {"normal": 3}, duration_s=60.0)
    with pytest.raises(DatasetError, match="not empty"):
        build_dataset(cfg, target, counts={"normal": 3}, duration_s=60.0)
    build_dataset(cfg, target, counts={k: 0 for k in DATASET_KINDS} | {"normal": 2}, duration_s=60.0, force=True)
    assert len(load_manifest(target)["sets"]["normal"]["record_ids"]) == 2


def test_bad_arguments(cfg, tmp_path):
    with pytest.raises(GeneratorError, match="unknown dataset kinds"):
        build_dataset(cfg, tmp_path / "a", counts={"strange": 1})
    with pytest.raises(GeneratorError, match="integers"):
        build_dataset(cfg, tmp_path / "b", counts={"normal": -1})
    with pytest.raises(DatasetError, match="not found"):
        load_record(tmp_path, "normal-0000")
    with pytest.raises(GeneratorError):
        generate_record(cfg, "unknown", 0)
