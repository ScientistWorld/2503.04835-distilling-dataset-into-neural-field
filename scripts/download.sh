#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.16 GB
# Estimated disk usage after extraction: 0.17 GB
#
set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py ]; then
  wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P data/downloads
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi
