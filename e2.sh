python test.py \
    --save_path ./outputs/nagl_mvtec_to_visa_1 \
    --image_size 448 \
    --dataset VisA \
    --n_shots 1 \
    --a_shots 1 \
    --num_learnable_proxies 25 \
    --num_seeds 1 \
    --eval_segm \
    --data_root /root/autodl-tmp/dataset/Convert_VisA > ./results/nagl_mvtec_to_visa_1.txt 2>&1 &