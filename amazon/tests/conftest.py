"""One pipeline run on made-up data, shared by every test file, and the readers the tests use."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path[:0] = [str(SRC / "tools"), str(SRC)]

from make_synthetic_dataset import make  # noqa: E402


def read_rows(path):
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    return [line.split("\t") for line in lines]


def read_lists(path, column):
    header, *rows = read_rows(path)
    assert header == ["source1_entity_id", column]
    assert len({s1 for s1, _ in rows}) == len(rows), "a Source 1 id has more than one row"
    lists = {s1: ids.split(",") if ids else [] for s1, ids in rows}
    assert all(len(set(ids)) == len(ids) for ids in lists.values()), "an id list has duplicates"
    return lists


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("made_up")
    make(tmp / "data")
    paths = {"data_dir": tmp / "data", "work_dir": tmp / "work", "output_dir": tmp / "output"}
    overrides = ["runtime.n_jobs=2"] + [f"paths.{key}={value}" for key, value in paths.items()]
    cmd = [sys.executable, str(SRC / "run.py"), "all", "--config", str(ROOT / "config_mini.yaml")]
    for item in overrides:
        cmd += ["--set", item]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, (res.stdout + res.stderr)[-4000:]
    return {"overrides": overrides,
            "test": tmp / "data" / "test",
            "matches": read_lists(tmp / "output" / "matching_results.tsv", "matched_entity_ids"),
            "candidates": read_lists(tmp / "output" / "candidate_pairs.tsv", "candidate_entity_ids"),
            "report": json.loads((tmp / "work" / "reports" / "test_decode.json").read_text())}
