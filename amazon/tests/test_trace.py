"""The web page must show what the pipeline did. These checks compare the exported trace with a fresh run."""
import json

import numpy as np
import pytest

import export_trace as T
from ber import data
from ber.config import load_config
from ber.features import feature_columns
from ber.inference import load_models
from ber.prune import load_pairs
from conftest import ROOT, read_lists, read_rows
from make_synthetic_dataset import TRADES, Maker, rude

COMMITTED = ROOT.parent / "web" / "public" / "trace"


@pytest.fixture(scope="session")
def cfg(run):
    return load_config(ROOT / "config_mini.yaml", run["overrides"])


@pytest.fixture(scope="session")
def trace(cfg):
    return T.build(cfg)


@pytest.fixture(scope="session")
def committed():
    def read(name):
        return json.loads((COMMITTED / name).read_text(encoding="utf-8"))

    meta = read("meta.json")
    return {"meta": meta, "countries": {country: read(c["file"]) for country, c in meta["countries"].items()}}


def businesses(trace):
    """(country, business as listed, its trace) for every Source 1 business."""
    for country, t in trace["countries"].items():
        for record, b in zip(t["records"], t["businesses"]):
            yield t, record, b


def ids(t, rows):
    return [t["records"][r][0] for r in rows]


def test_choices_and_candidates_are_the_two_output_files(run, trace):
    seen = 0
    for t, record, b in businesses(trace):
        assert ids(t, b["chosen"]) == run["matches"][record[0]]
        assert set(ids(t, [k[0] for k in b["kept"]])) == set(run["candidates"][record[0]])
        assert {k[0] for k in b["kept"]} <= {f[0] for f in b["found"]}
        seen += 1
    assert seen == len(run["matches"]) == 600


def test_answers_are_the_generated_ground_truth(run, trace):
    truth = read_lists(run["test"] / "test_ground_truth.tsv", "matched_entity_ids")
    for t, record, b in businesses(trace):
        assert sorted(ids(t, b["answer"])) == sorted(truth[record[0]])
        chosen, answer = set(b["chosen"]), set(b["answer"])
        hits = len(chosen & answer)
        f = 1.0 if not chosen and not answer else 1.25 * hits / (len(chosen) + 0.25 * len(answer))
        assert b["f05"] == pytest.approx(f, abs=1e-4)


def test_probabilities_and_reasons_are_the_models(cfg, trace):
    pairs = T.score_again(cfg)
    assert np.abs(pairs["p_again"] - pairs["p"]).max() < 1e-6
    parts = pairs[["start"] + list(T.REASONS)].sum(axis=1)
    assert np.abs(parts - pairs["log_odds"]).max() < 1e-9
    assert len(pairs) == len(load_pairs(cfg, "test", ["s1"]))
    shown = [k for _, _, b in businesses(trace) for k in b["kept"]]
    assert len(shown) == len(pairs)
    assert max(k[1] for k in shown) == pytest.approx(pairs["p"].max(), abs=1e-4)
    models, _ = load_models(cfg)
    assert models[0].feature_name() == feature_columns(cfg)


def test_every_feature_has_one_reason_and_every_search_one_label(cfg):
    for column in feature_columns(cfg):
        assert sum(T.belongs(column, reason) for reason in T.REASONS) == 1, column
    labelled = [column for group in T.found_columns(cfg).values() for column in group]
    searches = [c for c in feature_columns(cfg) if c.startswith(("sc_", "key_"))]
    assert sorted(labelled) == sorted(searches)


def test_the_number_chosen_has_the_highest_expected_f05(trace):
    for _, record, b in businesses(trace):
        assert int(np.argmax(b["expected"])) == len(b["chosen"]), record


def test_only_generated_records_are_shown(run, trace):
    made = {tuple(row) for src in (1, 2, 3) for row in read_rows(run["test"] / f"test_source{src}.tsv")[1:]}
    for country, t in trace["countries"].items():
        for record in t["records"]:
            assert "FAKE" in record[0]
            assert (record[0], record[2], record[3], country) in made


def test_no_record_is_rude(run, committed):
    """Random syllables can spell anything. Checked on the committed page and on both splits of the generated data."""
    shown = [text for t in committed["countries"].values() for r in t["records"] for text in r[2:]]
    made = [text for path in run["test"].parent.rglob("*_source?.tsv") for row in read_rows(path)[1:] for text in row[1:3]]
    assert len(shown) > 10_000 and len(made) > 20_000
    assert [text for text in shown + made if rude(text)] == []


def test_a_rude_word_is_replaced_by_one_of_the_same_length():
    maker, plain = Maker(0), Maker(0)
    plain.fit = lambda word: word  # the same draws, with nothing replaced
    words = [(maker.word().lower(), plain.word().lower()) for _ in range(5000)]
    assert len({new for new, _ in words}) == len(words)
    assert 0 < sum(new != old for new, old in words) < 500
    for new, old in words:
        assert len(new) == len(old)
        assert not any(rude(new + trade) for trade in TRADES)


def test_data_that_the_generator_did_not_write_is_refused(cfg, run, tmp_path):
    T.check_data(run["test"].parent)
    for path in run["test"].parent.rglob("*.tsv"):
        copy = tmp_path / path.relative_to(run["test"].parent)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    other = tmp_path / "test" / "test_source2.tsv"
    T.check_data(tmp_path)
    other.write_text(other.read_text(encoding="utf-8").replace("FAKE", "", 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="made-up"):
        T.check_data(tmp_path)


@pytest.mark.parametrize("change", [
    {"type": "threshold", "t": 0.5}, {"exclusivity": "none"}, {"alpha": 0.5}, {"floor": 0.3},
    {"add_low": 0.3, "add_sim": 0.9}, {"reassign": True}])
def test_a_rule_the_page_does_not_explain_is_refused(cfg, change):
    dec = {"exclusivity": "hard", "type": "expected_f", "gamma": 1.25, "floor": 0.0, "alpha": 0.0}
    T.check_rules(cfg, dec)
    with pytest.raises(SystemExit, match="does not explain"):
        T.check_rules(cfg, {**dec, **change})


def test_added_lookalikes_in_training_are_refused(cfg):
    dec = {"exclusivity": "hard", "type": "expected_f", "gamma": 1.0, "floor": 0.0, "alpha": 0.0}
    with pytest.raises(SystemExit, match="lookalikes"):
        T.check_rules({**cfg, "augment": {"branch_frac": 0.3}}, dec)


def test_the_committed_files_are_a_fresh_export(trace, committed):
    """What the page shows, compared with a new run: exact, but for the last digits of a score on another CPU."""
    saved, fresh = committed["meta"], trace["meta"]
    assert saved["source_hash"] == T.source_hash(), "the pipeline changed: export the trace again (see web/README.md)"
    assert {k: v for k, v in saved.items() if k != "python"} == {k: v for k, v in fresh.items() if k != "python"}
    for country, t in trace["countries"].items():
        c = committed["countries"][country]
        assert [c[k] for k in ("country", "made_up", "sources", "records")] == [t[k] for k in ("country", "made_up", "sources", "records")]
        assert len(c["businesses"]) == len(t["businesses"]) == t["sources"]
        for record, old, new in zip(t["records"], c["businesses"], t["businesses"]):
            for exact in ("found", "chosen", "answer"):
                assert old[exact] == new[exact], (record[0], exact)
            assert [k[0::2] for k in old["kept"]] == [k[0::2] for k in new["kept"]], record[0]
            assert old["expected"] == pytest.approx(new["expected"], abs=1e-3)
            assert old["f05"] == pytest.approx(new["f05"], abs=1e-3)
            for a, b in zip(old["kept"], new["kept"]):
                assert [a[1], *a[3]] == pytest.approx([b[1], *b[3]], abs=0.02), record[0]
