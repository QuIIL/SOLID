#!/bin/bash
# SOLID on PANDA, BRACS, TCGA-NSCLC and DHMC-RCC -> TCGA-RCC with TITAN and Prov-GigaPath patch features.
# Point the feature directories to your TRIDENT outputs (20x magnification, no overlap).
# PANDA, BRACS, TCGA-NSCLC: 5-fold cross-validation. RCC: trained on DHMC-RCC, tested on TCGA-RCC.
# Learning rate (Section 3.5): 3e-5 on PANDA, 1e-3 on BRACS, TCGA-NSCLC and RCC (the defaults of train.py).
set -e
cd "$(dirname "$0")/.."
TITAN=20x_512px_0px_overlap/features_conch_v15          # CONCH v1.5, the patch encoder of TITAN, 512-px tiles
TITAN_NSCLC=20x_256px_0px_overlap/features_conch_v15    # TCGA-NSCLC: CONCH v1.5 features from 256-px tiles
GIGAPATH=20x_256px_0px_overlap/features_gigapath        # Prov-GigaPath tile encoder, 256-px tiles

for ENC in titan gigapath; do
    if [ $ENC = titan ]; then DIR=$TITAN; DIR_NSCLC=$TITAN_NSCLC; else DIR=$GIGAPATH; DIR_NSCLC=$GIGAPATH; fi
    python train.py --dataset panda --feat_dir /data/PANDA/$DIR --name solid_$ENC
    python train.py --dataset bracs --feat_dir /data/BRACS/$DIR --name solid_$ENC
    python train.py --dataset nsclc --feat_dir /data/TCGA-NSCLC/$DIR_NSCLC --name solid_$ENC
    python train.py --dataset rcc --name solid_$ENC \
        --feat_dir dhmc=/data/DHMC-RCC/$DIR --feat_dir tcga=/data/TCGA-RCC/$DIR
done
