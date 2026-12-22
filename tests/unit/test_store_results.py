"""Step 6.8b (TD-54): saved experiment results go into `evaluation_results` unchanged, without duplicates."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ecg_phase_ai.evaluation import StoreError, discover, flatten_results, store_file
from ecg_phase_ai.storage import open_database

DATA = {"step": "6.7", "split": "test", "method": "pct", "seeds": [42, 43],
        "models": [{"family": "dense_ae", "input": "A", "seed": 42, "model": "dense_A_s42", "threshold": 1.5, "roc_auc": 0.938, "note": None,
                    "verdict": "not shown", "inf": float("nan"), "ok": True, "records": [{"record": "203", "fpr": 0.41}, {"record": "105", "fpr": 0.13}]},
                   {"family": "pca", "input": "A", "seed": 0, "roc_auc": 0.94}]}


def rows_of(data=DATA):
    return flatten_results(json.loads(json.dumps(data)), experiment="test_models", source="test_models/results.json", created_at="2026-12-16T00:00:00+00:00")


def test_every_finite_number_becomes_one_row_with_its_context():
    rows, stats = rows_of()
    by = {(r[1], r[6]): r for r in rows}
    auc = by[("dense_A_s42", "models.roc_auc")]
    assert auc[7] == pytest.approx(0.938) and auc[4] == "test" and auc[5] == "test_models" and auc[2] == "step-6.7"
    assert by[("pca_A_s0", "models.roc_auc")][7] == pytest.approx(0.94)
    fpr = {(r[1], json.loads(r[8])["context"]["record"]): r[7] for r in rows if r[6] == "models.records.fpr"}
    assert fpr == {("dense_A_s42", "203"): 0.41, ("dense_A_s42", "105"): 0.13}
    assert stats["null"] == 1 and stats["not_finite"] == 1 and stats["not_stored_list_values"] == 2  # seeds [42, 43]


def test_texts_have_no_value_and_identity_keys_are_not_rows():
    rows, _ = rows_of()
    verdict = [r for r in rows if r[6] == "models.verdict"][0]
    assert verdict[7] is None and json.loads(verdict[8])["text"] == "not shown"
    names = {r[6] for r in rows}
    assert not names & {"models.family", "models.seed", "models.model", "step", "split"}


def test_eval_ids_are_unique_and_stable():
    a, _ = rows_of()
    b, _ = rows_of()
    assert len({r[0] for r in a}) == len(a)
    assert [r[0] for r in a] == [r[0] for r in b]


def test_not_an_object_is_rejected():
    with pytest.raises(StoreError):
        flatten_results([1, 2], experiment="x", source="x/results.json", created_at="t")


@pytest.fixture
def root(tmp_path):
    for name in ("test_models", "inputs"):
        (tmp_path / "exp" / name).mkdir(parents=True)
        (tmp_path / "exp" / name / "results.json").write_text(json.dumps({"step": "6.x", "split": "val", "a": {"b": 1.5}}), encoding="utf-8")
    return tmp_path / "exp"


def test_store_replaces_instead_of_duplicating(root, tmp_path):
    conn = open_database(tmp_path / "t.db")
    files = discover(root)
    assert [f.parent.name for f in files] == ["inputs", "test_models"]
    for _ in range(2):
        for f in files:
            store_file(conn, f)
    assert conn.execute("SELECT COUNT(*) FROM evaluation_results").fetchone()[0] == 2
    (root / "inputs" / "results.json").write_text(json.dumps({"step": "6.x", "split": "val", "a": {"c": 2.0}}), encoding="utf-8")
    store_file(conn, root / "inputs" / "results.json")
    got = {(r["experiment"], r["metric_name"], r["value"]) for r in conn.execute("SELECT * FROM evaluation_results")}
    assert got == {("inputs", "a.c", 2.0), ("test_models", "a.b", 1.5)}
    conn.close()


def test_dry_run_writes_nothing(root, tmp_path):
    conn = open_database(tmp_path / "t.db")
    r = store_file(conn, root / "inputs" / "results.json", dry_run=True)
    assert r["rows"] == 1 and conn.execute("SELECT COUNT(*) FROM evaluation_results").fetchone()[0] == 0
    conn.close()


def test_script_end_to_end(root, tmp_path):
    db = tmp_path / "s.db"
    proc = subprocess.run([sys.executable, str(Path(__file__).parents[2] / "scripts" / "store_evaluation_results.py"), "--root", str(root), "--db", str(db)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "rows in evaluation_results now: 2" in proc.stdout
    (root / "inputs" / "results.json").write_text("{broken", encoding="utf-8")
    bad = subprocess.run([sys.executable, str(Path(__file__).parents[2] / "scripts" / "store_evaluation_results.py"), "--root", str(root), "--db", str(db)],
                         capture_output=True, text=True)
    assert bad.returncode == 1 and "cannot be read" in bad.stderr
