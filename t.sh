#!/bin/bash
#SBATCH --job-name=wsx
#SBATCH --partition=mixed
#SBATCH --output=./outputs/bism_visa3.txt
#SBATCH --exclude=R7525-1,R7525-2

python train.py \
  --data_root /gpool/home/wangshaoxiong/dataset \
  --fold 0 \
  --epoch 20 \
  --batch_size 8 \
  --image_size 448 \
  --print_freq 50 \
  --n_shot 1 \
  --a_shot 1 \
  --learning_rate 1e-5 \
  --num_learnable_proxies 25 \
  --save_path ./outputs/bism_visa3
