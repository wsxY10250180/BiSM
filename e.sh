#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --partition=mixed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --output=./results/fig.txt

python test.py \
    --save_path ./outputs/AMCA_DRPMF \
    --image_size 448 \
    --dataset VisA \
    --n_shots 1 \
    --a_shots 1 \
    --num_learnable_proxies 25 \
    --num_seeds 3 \
    --eval_clf \
    --data_root /gpool/home/wangshaoxiong/dataset/Convert_VisA/1cls