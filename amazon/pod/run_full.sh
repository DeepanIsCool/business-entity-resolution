#!/usr/bin/env bash
# Usage: bash pod/run_full.sh <challenge_dir>   (challenge_dir holds dataset/ and utils/)
set -euo pipefail
CH=$(cd "${1:-..}" && pwd)
cd "$(dirname "$0")/.."
D=(--set paths.data_dir=$CH/dataset --set paths.validator=$CH/utils/validate_submission.py)

run() {
  local W=$1; shift
  mkdir -p $W/logs
  python src/run.py "$@" --set paths.work_dir=./$W "${D[@]}" 2>&1 | tee -a $W/logs/console.log
}

# lexicon <version> <strict> <work dir>: use a saved artifacts/lexicon_<version>.json, or learn one from the challenge files.
# strict = true keeps only legal forms as generic words in a country without labels.
lexicon() {
  mkdir -p $3/models
  [ -f $3/models/lexicon.json ] && return
  if [ -f artifacts/lexicon_$1.json ]; then
    cp artifacts/lexicon_$1.json $3/models/lexicon.json
  else
    run $3 lexicon --set normalize.strict_generic_unlabelled=$2
  fi
}

B=work_base
lexicon v6 true $B
lexicon v5 false work_v5
mkdir -p work_v6/models
cp $B/models/lexicon.json work_v6/models/lexicon.json
run $B prep --split train --set augment.branch_frac=0
run $B block --split train --set augment.branch_frac=0
run $B prune_fit --set augment.branch_frac=0

for V in v6 v5; do
  W=work_$V
  X=(--set augment.vocab=true)
  [ $V = v5 ] && X=(--set augment.vocab=false)
  cp $B/models/prune.txt $W/models/prune.txt
  for S in "prep --split train" "prep --split test" "block --split train" "block --split test" \
           "prune --split train" "prune --split test" features train "predict --split test" \
           xenc_train "xenc_score --split train" "xenc_score --split test" stack; do
    run $W $S "${X[@]}"
  done
  run $W decode --split test --set paths.output_dir=./output_$V "${X[@]}"
done

mkdir -p output
python src/tools/ensemble_intersect.py --primary output_v6/matching_results.tsv \
  --secondary output_v5/matching_results.tsv --out output/matching_results.tsv
cp output_v6/candidate_pairs.tsv output/candidate_pairs.tsv
python $CH/utils/validate_submission.py --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv --test-dir $CH/dataset/test
