# Business Entity Resolution: Amazon ML Challenge 2026

This pipeline matches every Source 1 business to its Source 2 and Source 3 records. It writes two files: `output/matching_results.tsv` and `output/candidate_pairs.tsv`.

Public leaderboard score of the final submission: **macro F0.5 0.980603**.

No external data or lookups are used. Every lexicon is mined from the provided files, and every model and library is MIT, BSD, Apache-2.0 or ISC licensed.

## 1. What you need

| | Used for the submission |
|---|---|
| GPU | 1× NVIDIA A40, 48 GB. Any GPU with 24 GB or more works. |
| CPU / RAM | 8 vCPU, 50 GB RAM. 64 GB is recommended. |
| Python | 3.12.3 |
| Time | About 14 hours end to end on that machine. |

## 2. Folder layout

Put this folder next to the official challenge files. In the GitHub repo, this folder is `amazon/`; in the submission zip, it is `code/business_entity_resolution/`.

```
<challenge_dir>/
├── dataset/train/*.tsv   dataset/test/*.tsv
├── utils/validate_submission.py
└── business_entity_resolution/      <- this folder
```

## 3. Install

```bash
cd business_entity_resolution
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On the first GPU stage, the cross-encoder `BAAI/bge-reranker-v2-m3` is downloaded from Hugging Face, pinned to revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.

## 4. Run the final method

Run this one command from inside `business_entity_resolution/`:

```bash
bash pod/run_full.sh ..
```

The argument is the challenge folder, the one that holds `dataset/` and `utils/`. The script does six things:

1. **Lexicons.** It learns two lexicons from the challenge files, one for each run below.
2. **Base ranker.** It fits the first-stage candidate ranker (`prune.txt`) on the plain, un-augmented train data, in `work_base/`.
3. **v6 run.** It runs the full pipeline with `config.yaml`, in `work_v6/`, and writes `output_v6/`. The submitted v6 run scored 0.979333 on the public leaderboard.
4. **v5 run.** It runs the same pipeline again, in `work_v5/`, with two differences:
   - `augment.vocab=false`: the synthetic distractors use random words, not the mined qualifier vocabulary;
   - its lexicon is learned with `normalize.strict_generic_unlabelled=false`, explained below.

   It writes `output_v5/`. The submitted v5 run scored 0.978259.
5. **Ensemble.** It keeps a match only if both v6 and v5 predict it, and writes `output/matching_results.tsv`. The candidate file is v6's, so every final match is one of the candidates.
6. **Check.** It runs the official validator on `output/`.

Every stage is resumable. If the machine stops, re-run the same command and finished work is skipped. Add `--force` to a single `python src/run.py ...` call to redo that stage.

### Why the two lexicons

The two lexicons differ only in France:
- **v5** treats 36 frequent tail words as generic.
- **v6** strips only legal forms (`sarl`, `sas`, `sa`, ...). This is `normalize.strict_generic_unlabelled: true` in `config.yaml`.

The US and India entries are identical in both.

The two files behind the leaderboard score are not in this repo, because they hold words and place names from the challenge data. The script learns them again. The learning step now breaks ties between equal counts in a fixed order, which the submitted runs did not, so a new lexicon could differ slightly. To use saved lexicons instead, put them in `artifacts/` as `lexicon_v6.json` and `lexicon_v5.json`.

### How close a rerun gets

- **Byte-identical:** the ensemble step, given the same v6 and v5 files.
- **Learned again:** the two lexicons, with the small difference described above.
- **Seeded, but can vary slightly:** everything before the cross-encoder. All seeds are fixed in `config.yaml`, but multi-threaded LightGBM can vary slightly when the CPU count differs.
- **Not bit-deterministic:** cross-encoder fine-tuning on a GPU.

A rerun therefore follows the same method, but its output will not match byte for byte. The full run has not been repeated with newly learned lexicons, so its score is not known.

## 5. Pipeline stages

`pod/run_full.sh` calls `python src/run.py <stage>` in this order:

| Stage | What it does |
|---|---|
| `lexicon` | Mines generic tokens, aliases, transliteration, the geography hierarchy, placeholders and France anchors. |
| `prep` | Normalises names and addresses. On train, it adds synthetic nearby-branch distractors (`augment`). |
| `block` | Generates candidates per country: word and char TF-IDF top-k in both directions, plus capped exact keys. |
| `prune_fit` / `prune` | A LightGBM ranker keeps the top 25 candidates per S1. These pairs become `candidate_pairs.tsv`. |
| `features` / `train` | Pair features, then LightGBM with monotone constraints, 5-fold GroupKFold out-of-fold predictions and isotonic calibration. |
| `predict` | Scores the test pairs. |
| `xenc_train` / `xenc_score` | Fine-tunes the bge-reranker-v2-m3 cross-encoder, then scores the uncertain pairs. |
| `stack` | A stacker combines stage 1 and the cross-encoder. It is kept only if the untouched G3 holdout improves. |
| `decode` | One S1 per record, exact expected-F0.5 set decoding, the soft branch rule and the France offset. Writes both TSVs. |

All settings are in `config.yaml`. To override any value, pass `--set key=value`.

To smoke-test the pipeline in about 2 minutes:

```bash
python src/tools/make_mini_dataset.py --data-dir ../dataset --out ../dataset_mini
python src/run.py all --config config_mini.yaml
```

Without the challenge files, `pytest tests -q` runs the same stages on a small made-up dataset. It needs only `requirements-smoke.txt`.

## 6. Code layout

```
config.yaml, config_mini.yaml    settings (full data / smoke test)
requirements.txt                 pinned dependencies
requirements-smoke.txt           the same pins without the GPU packages, plus pytest
pod/run_full.sh                  the final method, start to finish
src/run.py                       command-line entry point
src/ber/                         pipeline package (one module per stage)
src/tools/ensemble_intersect.py  final v6 ∩ v5 ensemble
src/tools/package_submission.py  builds <team>_submission.zip; --doc adds the methodology document
src/tools/make_mini_dataset.py   small dataset for smoke tests, cut from the challenge files
src/tools/make_synthetic_dataset.py  small made-up dataset for smoke tests
src/tools/export_trace.py        writes one made-up run, step by step, for the page in web/
tests/test_smoke.py              end-to-end smoke test on the made-up dataset
tests/test_trace.py              checks the exported run against a fresh one
```

## 7. Licences

- **Libraries:**
  - LightGBM, RapidFuzz, jellyfish, sparse_dot_topn: MIT
  - scikit-learn, numpy, scipy, pandas: BSD
  - pyarrow, transformers: Apache-2.0
  - anyascii: ISC
  - torch: BSD-3
- **Neural model:** `BAAI/bge-reranker-v2-m3`, Apache-2.0, 567.8M parameters. It is the only neural model, far below the 8B limit.
