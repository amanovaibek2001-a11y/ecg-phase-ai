"""Writing the saved experiment results into the table `evaluation_results` (step 6.8b, TD-54).

The experiment scripts of Phase 6 save their numbers as `experiments/<name>/results.json`. This module copies them into the database
WITHOUT recomputing or interpreting anything: every number in the file becomes one row, every short text (a verdict) one row without a value.
The row says where it came from (file, path inside the file, indices of lists, model, input, seed, record). Nothing is invented: a value that is
not in the file is not in the table; numbers that are not finite (saved as null) and long lists of bare numbers are not stored and are counted.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ecg_phase_ai.storage import write_transaction

# Keys whose scalar value names WHAT a block of numbers belongs to. They become the context of the numbers below them, not rows.
IDENTITY = ("family", "input", "seed", "model", "branch", "record", "stem", "calibration_set", "method", "n_cal", "variant")
META = ("step", "split", "dataset")  # top level only: they describe the whole file
MAX_TEXT = 300


class StoreError(RuntimeError):
    """A results file cannot be read or stored."""


def _scalar(v) -> bool:
    return isinstance(v, (str, int, float)) and not isinstance(v, bool)


def _walk(node, keys, idx, ctx, out, stats):
    if isinstance(node, dict):
        local = dict(ctx)
        for k, v in node.items():
            if k in IDENTITY and _scalar(v):
                local[k] = v
        for k, v in node.items():
            if k in IDENTITY and _scalar(v):
                continue
            _walk(v, keys + (str(k),), idx, local, out, stats)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            if isinstance(v, (dict, list)):
                _walk(v, keys, idx + (i,), ctx, out, stats)
            else:
                stats["not_stored_list_values"] += 1
    elif isinstance(node, bool):
        out.append((keys, idx, ctx, 1.0 if node else 0.0, None))
    elif isinstance(node, (int, float)):
        if math.isfinite(float(node)):
            out.append((keys, idx, ctx, float(node), None))
        else:
            stats["not_finite"] += 1
    elif isinstance(node, str):
        if len(node) <= MAX_TEXT:
            out.append((keys, idx, ctx, None, node))
        else:
            stats["long_text"] += 1
    else:  # null
        stats["null"] += 1


def model_id_of(ctx: dict) -> str | None:
    if "model" in ctx:
        return str(ctx["model"])
    if "stem" in ctx:
        return Path(str(ctx["stem"])).name
    if "family" in ctx:
        parts = [str(ctx["family"])] + ([str(ctx["input"])] if "input" in ctx else []) + ([f"s{ctx['seed']}"] if "seed" in ctx else [])
        return "_".join(parts)
    return None


def flatten_results(data: dict, *, experiment: str, source: str, created_at: str) -> tuple[list[tuple], dict]:
    """Rows (tuples in the column order of `evaluation_results`) and counts of what was not stored."""
    if not isinstance(data, dict):
        raise StoreError(f"{source}: the top level of the file is not an object")
    stats = {"not_stored_list_values": 0, "not_finite": 0, "null": 0, "long_text": 0}
    top = {k: data[k] for k in META if k in data and _scalar(data[k])}
    body = {k: v for k, v in data.items() if k not in top}
    found: list[tuple] = []
    _walk(body, (), (), {}, found, stats)
    step = top.get("step")
    rows = []
    for keys, idx, ctx, value, text in found:
        name = ".".join(keys) or "value"
        digest = hashlib.sha1(f"{source}|{keys}|{idx}".encode("utf-8")).hexdigest()[:24]
        details = {"source": source, "step": step, "path": list(keys), "list_index": list(idx), "context": ctx}
        if text is not None:
            details["text"] = text
        rows.append((f"ev_{digest}", model_id_of(ctx), f"step-{step}" if step is not None else None, top.get("dataset"), top.get("split"),
                     experiment, name, value, json.dumps(details, ensure_ascii=False, sort_keys=True), created_at))
    stats["rows"] = len(rows)
    stats["numeric"] = sum(1 for r in rows if r[7] is not None)
    stats["text"] = len(rows) - stats["numeric"]
    return rows, stats


def discover(root: str | Path) -> list[Path]:
    """`<root>/<name>/results.json` files, sorted."""
    return sorted(Path(root).glob("*/results.json"))


def read_results(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"{path}: cannot be read as JSON ({exc})") from exc


def store_file(conn: sqlite3.Connection, path: Path, *, created_at: str | None = None, dry_run: bool = False) -> dict:
    """Replace the rows of one experiment by the rows of its results file (a repeated run gives the same table, no duplicates)."""
    experiment = path.parent.name
    stamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, stats = flatten_results(read_results(path), experiment=experiment, source=f"{experiment}/{path.name}", created_at=stamp)
    if not dry_run:
        with write_transaction(conn):
            conn.execute("DELETE FROM evaluation_results WHERE experiment = ?", (experiment,))
            conn.executemany("INSERT INTO evaluation_results (eval_id, model_id, run_id, dataset_id, split, experiment, metric_name, value, details_json, created_at) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return {"experiment": experiment, **stats}
