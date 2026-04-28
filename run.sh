#!/bin/bash
# run.sh - Build and run the CUDA batch image blur pipeline

set -e

echo "=== Building ==="
make clean build

echo ""
echo "=== Running on images/ directory ==="
mkdir -p output logs

./batchBlur.exe \
    -i images \
    -o output \
    -l logs/run.log \
    -t 256

echo ""
echo "=== Log output ==="
cat logs/run.log