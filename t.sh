#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --partition=mixed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --exclude=R760XA-3
#SBATCH --output=./outputs/mvtec.txt

python train.py \
  --data_root /gpool/home/wangshaoxiong/dataset \
  --fold 0 \
  --epoch 20 \
  --batch_size 8 \
  --image_size 448 \
  --print_freq 50 \
  --n_shot 2 \
  --a_shot 1 \
  --learning_rate 1e-5 \
  --num_learnable_proxies 25 \
  --save_path ./outputs/AMCA_DRPMF_mvtec
