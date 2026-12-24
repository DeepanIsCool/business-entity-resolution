"""End-to-end smoke test on made-up data: every CPU stage of config_mini.yaml, then checks on the two output files.

The cross-encoder and stacker need a GPU and are off in config_mini.yaml, so they are not covered here.
The score is only compared with trivial answers on the same made-up data. It says nothing about the real task.
"""
import subprocess
import sys

import pytest

from conftest import SRC, read_lists, read_rows
from make_synthetic_dataset import make


def macro_f05(pred, truth):
    """The challenge metric written out from its formula, independent of ber.metrics."""
    total = 0.0
    for s1, t in truth.items():
        p, t = set(pred[s1]), set(t)
        if not p and not t:
            total += 1.0
        elif p & t:
            precision, recall = len(p & t) / len(p), len(p & t) / len(t)
            total += 1.25 * precision * recall / (0.25 * precision + recall)
    return total / len(truth)


def test_every_source1_record_has_one_row(run):
    s1 = {row[0] for row in read_rows(run["test"] / "test_source1.tsv")[1:]}
    assert set(run["matches"]) == s1
    assert set(run["candidates"]) == s1


def test_matches_are_known_candidates(run):
    known = {row[0] for src in (2, 3) for row in read_rows(run["test"] / f"test_source{src}.tsv")[1:]}
    for s1, ids in run["matches"].items():
        assert set(ids) <= set(run["candidates"][s1])
        assert len(run["candidates"][s1]) <= 25
        assert set(run["candidates"][s1]) <= known


def test_country_missing_from_train_gets_matches(run):
    train = {row[3] for row in read_rows(run["test"].parent / "train" / "train_source1.tsv")[1:]}
    france = [row[0] for row in read_rows(run["test"] / "test_source1.tsv")[1:] if row[3] == "France"]
    assert france and "France" not in train
    assert any(run["matches"][s1] for s1 in france)


def test_score_matches_the_report_and_beats_trivial_answers(run):
    truth = read_lists(run["test"] / "test_ground_truth.tsv", "matched_entity_ids")
    score = macro_f05(run["matches"], truth)
    assert score == pytest.approx(run["report"]["score"]["macro_f05"], abs=1e-9)
    nothing = macro_f05({s1: [] for s1 in truth}, truth)
    first_candidate = macro_f05({s1: ids[:1] for s1, ids in run["candidates"].items()}, truth)
    assert score > max(nothing, first_candidate)


def test_made_up_data_is_labelled_and_repeatable(run, tmp_path):
    make(tmp_path)
    data = run["test"].parent
    for path in sorted(data.rglob("*.tsv")):
        assert (tmp_path / path.relative_to(data)).read_bytes() == path.read_bytes()
        assert all("FAKE" in row[0] for row in read_rows(path)[1:])
    assert (data / "MADE_UP_DATA.txt").read_text().startswith("MADE-UP DATA")


@pytest.mark.parametrize("module", ["ber.metrics", "ber.decode", "ber.lexicons"])
def test_module_selftest(module):
    subprocess.run([sys.executable, "-m", module], cwd=SRC, check=True)
