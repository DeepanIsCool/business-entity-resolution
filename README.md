# Entity resolution for the Amazon ML Challenge 2026

Three sources list the same businesses in different ways. Names have typos, abbreviations, other scripts or a web
address in place of the name. Addresses lose parts or change order. No id is shared between the sources. For every
business in Source 1, this pipeline finds its records in Sources 2 and 3: several, one or none. The training data covers
the US and India. The test data adds France, which has no labels.

**Result: macro F0.5 0.980603 on the public leaderboard.** F0.5 weighs precision above recall, so merging two different
businesses costs more than missing a match.

## How it works

```mermaid
flowchart TD
    A[Records from three sources] --> B[Clean names and addresses]
    B --> C[Blocking: TF-IDF search and exact keys]
    C --> D[LightGBM ranker: keep 25 candidates per business]
    D --> E[LightGBM pair scorer]
    E -->|uncertain pairs| F[Cross-encoder]
    E --> G[Stacker and calibration]
    F --> G
    G --> H[F0.5 decoding: pick the set of matches]
    H --> I[Keep only matches that two runs agree on]
```

1. **Cleaning.** Abbreviations, legal forms, transliterations and place names are learned from the provided files, then
   used to normalise names and addresses.
2. **Blocking.** Word and character TF-IDF searches, in both directions, propose candidates within each country. Exact
   keys, such as house number plus street word, add more.
3. **Ranking.** A small LightGBM model keeps the 25 best candidates per business.
4. **Pair scoring.** A second LightGBM model scores each pair on name, address and house-number features. Isotonic
   regression turns its scores into probabilities.
5. **Cross-encoder.** A fine-tuned `bge-reranker-v2-m3` reads the raw text of the uncertain pairs. A stacker combines
   its score with the pair score, and the result is calibrated again.
6. **Decoding.** Each record goes to one business at most. For each business, the decoder picks the set of matches with
   the highest expected F0.5, which may be the empty set.
7. **Ensemble.** The pipeline runs twice with different settings. Only matches found by both runs are kept.

The training data has fewer nearby lookalike businesses than the test data, so synthetic ones are added for training: the
same name with one more word, at a house number close by.

## See it work

**[entity-resolution-walkthrough.vercel.app](https://entity-resolution-walkthrough.vercel.app)** follows one business
through the pipeline: the search, the ranking, the pair scores and the decision. It asks which listings you would match
first, then shows what the pipeline took and why. All 600 businesses on it are made up, and everything it shows is the
saved output of this code. Its source is in [web/](web/README.md).

```bash
cd web
npm ci
npm run dev
```

Like the smoke test below, it leaves out the cross-encoder, the stacker, the synthetic lookalikes added for training, the
branch rule, the France offset and the two-run ensemble.

## Try it on a laptop

The challenge data is not in this repo, and neither are the word lists learned from it. The smoke test writes a small
**made-up** dataset in the same file layout and runs the pipeline on it with `config_mini.yaml`, which leaves out the GPU
stages. It needs Python 3.12 and [uv](https://docs.astral.sh/uv/), and takes a minute or two.

```bash
cd amazon
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-smoke.txt
pytest tests -q
```

It checks the format of the two output files, that every match was a candidate, that the country missing from training
still gets matches, and that the score beats trivial answers. It does not cover the parts named above that the small run
leaves out.

To keep the files and read them, run the same steps by hand:

```bash
python src/tools/make_synthetic_dataset.py --out ../dataset_made_up
python src/run.py all --config config_mini.yaml --set runtime.n_jobs=2 \
  --set paths.data_dir=../dataset_made_up \
  --set paths.work_dir=./work_made_up \
  --set paths.output_dir=./output_made_up
```

The score this prints describes the made-up data only. It cannot be compared with the leaderboard score.

On macOS, LightGBM needs OpenMP (`brew install libomp`).

## The full run

The full run needs the challenge files, a GPU with at least 24 GB of memory and 50 GB of RAM. It took about 14 hours on
one NVIDIA A40. Its first step learns the word lists from the challenge files. [amazon/README.md](amazon/README.md) has
the commands, the settings and how close a rerun gets.

## Layout

| Path | What it holds |
|---|---|
| `amazon/src/ber/` | The pipeline, one module per stage |
| `amazon/src/run.py` | Command-line entry point |
| `amazon/src/tools/` | Ensemble, submission packaging and small test datasets |
| `amazon/tests/` | The smoke test, and checks that the web page shows what the pipeline did |
| `web/` | The page that follows one made-up business through the pipeline |
| `amazon/config.yaml`, `amazon/config_mini.yaml` | Settings for the full run and for small runs |
| `amazon/pod/run_full.sh` | The full run, start to finish |

No external data or lookups are used. The licences of the libraries and the model are listed in
[amazon/README.md](amazon/README.md#7-licences).
