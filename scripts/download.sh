#!/bin/bash
# Download all data needed for this environment (run on a node with internet).
# Idempotent: skips whatever is already in place.
#
# CIFAR-10 (python version) from the official site:
#   * the five training batches + batches.meta -> data/downloads/cifar-10-batches-py/
#     (what methods distill from; the dev slice is carved out of them by data/cifar.py)
#   * test_batch -> eval/test/data/ only, and only when the hidden evaluator
#     (eval/test/evaluate.py) is present. The test split is never placed under data/.
#   * the hidden evaluator also gets its own copy (hard link where possible) of the five
#     training batches in eval/test/data/, for its test-vs-dev consistency check.
#
# Estimated download size: 0.17 GB; disk use after extraction: 0.18 GB.
set -e

cd "$(dirname "$0")/.."

URL=https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
TRAIN_DIR=data/downloads/cifar-10-batches-py
TEST_DIR=eval/test/data

need_train=0
for f in data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5 batches.meta; do
  [ -e "$TRAIN_DIR/$f" ] || need_train=1
done
need_test=0
if [ -f eval/test/evaluate.py ] && [ ! -e "$TEST_DIR/test_batch" ]; then
  need_test=1
fi

if [ "$need_train" = 1 ] || [ "$need_test" = 1 ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  wget -q -O "$tmp/cifar-10-python.tar.gz" "$URL"
  echo "c58f30108f718f92721af3b95e74349a  $tmp/cifar-10-python.tar.gz" | md5sum -c -
  tar -xzf "$tmp/cifar-10-python.tar.gz" -C "$tmp"
  if [ "$need_train" = 1 ]; then
    mkdir -p "$TRAIN_DIR"
    for f in data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5 batches.meta; do
      [ -e "$TRAIN_DIR/$f" ] || mv "$tmp/cifar-10-batches-py/$f" "$TRAIN_DIR/$f"
    done
  fi
  if [ "$need_test" = 1 ]; then
    mkdir -p "$TEST_DIR"
    mv "$tmp/cifar-10-batches-py/test_batch" "$TEST_DIR/test_batch"
  fi
fi

if [ -f eval/test/evaluate.py ]; then
  mkdir -p "$TEST_DIR"
  for f in data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5; do
    [ -e "$TEST_DIR/$f" ] || cp -l "$TRAIN_DIR/$f" "$TEST_DIR/$f" 2>/dev/null || cp "$TRAIN_DIR/$f" "$TEST_DIR/$f"
  done
fi
