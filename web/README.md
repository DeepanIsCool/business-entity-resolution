# One business through the pipeline

A static page. It shows a made-up business and the listings closest to it, asks which ones you would match, then shows
what the pipeline took and how it got there: search, ranking, pair scores, decision.

**Every business is made up.** `amazon/src/tools/make_synthetic_dataset.py` invents them from random syllables, and swaps
out words that would be rude. Nothing here comes from the challenge files, and the scores on the page say nothing about
the real task.

## Run it

Node 22.12 or newer.

```bash
npm ci
npm run dev        # http://localhost:5173
npm test           # sentences, named cases, search, state, and that no answer shows before the compare
npm run build      # type check, then static files in dist/
npm run check      # after a build: walks dist/ in the installed Chrome at 1440, 768 and 390 px
```

`npm run check -- <folder>` also saves screenshots.

## Where the numbers come from

Nothing is scored in the browser. `public/trace/` holds one finished run of `amazon/config_mini.yaml` on the made-up
data, written by `amazon/src/tools/export_trace.py`:

- The chosen listings and the 25 candidates are read from the run's two output files. The probabilities come from its
  prediction files.
- The expected F0.5 for each number of listings comes from the decoder's own function. The export stops if it does not
  explain the choice for all 600 businesses.
- The reasons behind a score are LightGBM's own contributions, summed into six groups and averaged over the three models.
- The export refuses any data that the generator did not write, and any part of the full pipeline that the page lists as
  left out: the cross-encoder, the added lookalikes in training, the branch rule and the France offset.

`amazon/tests/test_trace.py` checks all of this against a fresh run, and compares the four saved files with a fresh
export. It also fails when the pipeline code has changed since the saved run was made. To make the run again (about a
minute, Python 3.12, see the main README for the install):

```bash
PYTHON=../amazon/.venv/bin/python scripts/trace.sh
npm test           # the named cases in src/cases.ts must still show what they say
```

The run is committed, not made at deploy time: LightGBM needs OpenMP, which a build image may not have, and another CPU
could move a score.

## Put it online

Any static host works. On Vercel: a project with `web` as its root directory and no environment variables. `vercel.json`
sets the security headers and the caching.

## Type

Anek, by The Anek Project Authors, under the SIL Open Font License (`public/fonts/OFL.txt`). Both files in `src/fonts/`
are cut from `@fontsource-variable/anek-latin` and `anek-devanagari` 5.3.1 with fonttools. The Hindi one holds only the
letters that the made-up listings use, at one width; a new letter in the data needs a new cut.
