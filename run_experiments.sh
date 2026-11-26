#!/usr/bin/env bash

set -e

for split in full random_8 uniform_8 random_16 uniform_16 random_32 uniform_32
do
    name="$split"

    if [ "$split" = "full" ]; then
        name="pilot"
    fi

    python train.py \
        --split "$split" \
        --iterations 3000 \
        --output "outputs/$name"

    python evaluate.py \
        --checkpoint "outputs/$name/checkpoint.pt" \
        --split val \
        --limit 20 \
        --output "outputs/${name}_eval"

    python export_ply.py \
        --checkpoint "outputs/$name/checkpoint.pt" \
        --output "outputs/$name/lego.ply"
done
