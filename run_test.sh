#!/usr/bin/env bash

set -e

for split in random_8 uniform_8 random_16 uniform_16 random_32 uniform_32 pilot
do
    python evaluate.py \
        --checkpoint "outputs/$split/checkpoint.pt" \
        --split test \
        --output "outputs/${split}_test"
done
