"""No record is in two of train / val / test, for the real files of the project (R-04, SRS 5.4).

The tests of the functions that build and verify the splits are in test_datasets.py and test_mitbih.py (small examples). Here the files that
the experiments actually use are checked, when they exist on this machine: the MIT-BIH protocol and every generated dataset.
"""

import json
from pathlib import Path

import pytest

from ecg_phase_ai.datasets import load_protocol, load_splits

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "data" / "metadata" / "mitbih_protocol.json"
DATASETS = sorted(p.parent for p in (ROOT / "data" / "generated").glob("*/splits.json")) if (ROOT / "data" / "generated").is_dir() else []


def assert_disjoint(parts: dict[str, list[str]]) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        assert len(parts[a]) == len(set(parts[a])), f"record repeated inside {a}"
        for b in names[i + 1 :]:
            assert not set(parts[a]) & set(parts[b]), f"{a} and {b} share {sorted(set(parts[a]) & set(parts[b]))}"


@pytest.mark.skipif(not PROTOCOL.is_file(), reason="no MIT-BIH protocol file on this machine")
def test_mitbih_protocol_files_do_not_overlap():
    protocol = load_protocol(PROTOCOL)  # also verifies that every record is in exactly one split and none excluded
    assert_disjoint(protocol["splits"])
    assert sum(len(v) for v in protocol["splits"].values()) == len(protocol["group_of"])
    assert not set(protocol["excluded"]) & {r for v in protocol["splits"].values() for r in v}


@pytest.mark.skipif(not DATASETS, reason="no generated dataset on this machine")
@pytest.mark.parametrize("directory", DATASETS, ids=lambda p: p.name)
def test_generated_dataset_splits_do_not_overlap(directory):
    splits = load_splits(directory)
    assert_disjoint({name: list(ids) for name, ids in splits.items()})
    raw = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    assert raw  # the file is not empty
