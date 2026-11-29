#!/bin/bash
# Retrain the Sprint 4 base model with every V3/V4 fix, on Shakespeare only.
#
# Why: Sprint 4 Track 1 fine-tuned runs/legacy/weights-numpy-d256-n2-bpe.json,
# a pre-fix model (init too big, one window per step, no held-out set, BPE
# merges from the first 200k chars). These runs use the same recipe as
# run_grid_v3.sh (regex BPE 4k, Adam 1e-3, cosine, batch 16, block 64,
# no dropout) on data/shakespeare-full.txt.
#
# Why Shakespeare and not corpus-combined: train_v3 holds out the LAST
# --val-frac of the text. corpus-combined ends in TinyStories, so its val_bpb
# would score children's stories. shakespeare-full ends in Venus and Adonis,
# a poem, so val is Shakespeare and contains none of the four plays.
#
# Two sizes: d256-n2 (same size as the legacy model, like for like) and
# d512-n4 (the best v3 architecture). Several epochs, since 5.4M chars is
# small; watch val_bpb for where it starts to memorize.
#
#   bash run_shakespeare_v3.sh
#   bash watch_v3.sh
set -e
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1
launch() {
  name=$1; shift
  mkdir -p "runs/v3/$name"
  nohup python3 -u benchmarks/train_v3.py --run-name "$name" \
    --corpus data/shakespeare-full.txt \
    --optimizer adam --lr 0.001 --batch-size 16 \
    --block-size 64 --dropout 0 --checkpoint-every 500 --eval-every 250 \
    --sample 0 --tokenizer bpe-regex --bpe-vocab 4096 "$@" \
    > /dev/null 2> "runs/v3/$name/stderr.log" &
  echo "Launched $name (pid $!)"
}
launch d256-n2-nodrop-rx4k-shakespeare --d-model 256 --n-layer 2 --epochs 4
launch d512-n4-nodrop-rx4k-shakespeare --d-model 512 --n-layer 4 --epochs 4
