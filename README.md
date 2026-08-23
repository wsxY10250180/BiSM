# BiSM

**Bi-Stream Modeling for Generalist Anomaly Detection with Original and Residual Representations**

BiSM is a query-guided few-shot generalist anomaly detection framework for image-level anomaly detection and pixel-level anomaly localization. It learns transferable anomaly knowledge on source categories and applies it directly to unseen target categories using only a few **normal** reference images, without target-domain fine-tuning or anomalous references at inference time.

The framework combines two complementary sources of evidence:

- **AMCA (Adaptive Margin-based Contrastive Adaptation)** operates in the original feature representation. A lightweight zero-initialized adapter and the Focal Margin Nearest-Neighbor (FMNN) loss improve normal-reference matching by compacting normal patches and separating anomalous patches from the normal manifold.
- **DRPMF (Dual Residual Pattern Mining and Fusion)** operates in the residual representation. It constructs query-specific residuals from the nearest normal correspondences, mines complementary anomalous and normal residual patterns, and reconnects them with semantic query features for localization.
- A frozen **DINOv2 ViT-S/14** backbone extracts patch-level features. The two stream scores are fused into a patch-level anomaly map, while the highest-scoring patches are aggregated for image-level prediction.

## Highlights

- Generalizes to unseen categories and domains without target-specific training.
- Requires only normal reference images during target-domain inference.
- Supports both image-level detection and pixel-level localization.
- Includes source-domain episodic training, multi-seed evaluation, metric aggregation, and analysis tools.
- Evaluated on MVTec AD, VisA, and cross-domain BraTS lesion detection in 1-, 2-, and 4-shot settings.

## Installation

The current environment was developed with Python, PyTorch 2.1.1, and CUDA 11.8. A CUDA-capable GPU is required by the current training and evaluation scripts.

```bash
git clone https://github.com/wsxY10250180/BiSM.git
cd BiSM

conda create -n bism python=3.10 -y
conda activate bism

pip install -r re.txt
pip install pyyaml opencv-python pandas matplotlib
```

The first run loads DINOv2 through `torch.hub`, so it requires network access or an existing local Torch Hub cache.

## Dataset preparation

### Source-domain training data

Training with `--data_mode mvtec_visa` expects MVTec AD and VisA under a common parent directory:

```text
<data_root>/
├── mvtec/
│   ├── meta.json
│   ├── bottle/
│   ├── cable/
│   └── ...
└── visa/
    ├── meta.json
    ├── candle/
    ├── capsules/
    └── ...
```

Each `meta.json` records the relative image path, mask path, category, anomaly type, and binary anomaly label. Generate the metadata after placing the datasets in the expected directories:

```bash
python -c "from pre_data.mvtec import MVTecSolver; MVTecSolver('/path/to/data/mvtec').run()"
python -c "from pre_data.visa import VisASolver; VisASolver('/path/to/data/visa').run()"
```

For VisA, `split_csv/1cls.csv` must exist below the supplied VisA root.

The `fold` argument controls the source/validation split:

| `--fold` | Training categories | Validation categories |
|---:|---|---|
| `0` | VisA | MVTec AD |
| `1` | MVTec AD | VisA |

### Target-domain evaluation data

Evaluation expects a MVTec-style directory layout:

```text
<dataset_root>/
└── <category>/
    ├── train/
    │   └── good/                 # use ok/ when appropriate
    ├── test/
    │   ├── good/
    │   └── <anomaly_type>/
    └── ground_truth/
        └── <anomaly_type>/
```

The mask filename must contain the corresponding test-image stem. The category and anomaly names currently recognized by the evaluator are defined in `utils/utils.py`. MVTec AD, VisA, BTAD, BraTS, and MPDD category lists are included; new datasets require adding their category/anomaly mapping there and their category list in `utils/post_eval_process.py`.

Download each dataset from its official source and follow its license and terms of use. Dataset files are not distributed in this repository.

## Training

The following example trains on MVTec AD categories and validates on VisA categories:

```bash
python train.py \
  --data_root /path/to/data \
  --data_mode mvtec_visa \
  --fold 1 \
  --epoch 20 \
  --batch_size 8 \
  --image_size 448 \
  --n_shot 1 \
  --a_shot 1 \
  --learning_rate 1e-5 \
  --num_learnable_proxies 25 \
  --save_path ./outputs/bism_mvtec_to_visa_1
```

The training loader samples normal and anomalous source-domain query episodes and uses their image- and pixel-level supervision. The current `--a_shot` option is retained by the episodic loader and checkpoint naming convention; BiSM does not consume anomalous support images during target-domain inference.

Training produces:

```text
<save_path>/
├── n_1_a_1_last.pth
├── n_1_a_1_i_best.pth    # selected by validation image AUROC
├── n_1_a_1_p_best.pth    # selected by validation pixel AUROC
└── time_measurements.csv
```

The frozen DINOv2 encoder and mask downsampler are excluded from optimization. The adapter, proxy banks, attention layers, and other task-specific modules are trained with AdamW.

## Evaluation

Before running evaluation, edit the following two settings near the top-level evaluation block in [`test.py`](test.py):

- `result_root`: replace the current server-specific path with a writable result directory.
- `delete_anomlay_maps`: set it to `False` if raw anomaly maps should be retained after metrics are computed.

The value passed to `--save_path` must contain checkpoints named for the requested shot configuration.

### Image-level anomaly detection

```bash
python test.py \
  --save_path ./outputs/bism_mvtec_to_visa_1 \
  --dataset VisA \
  --data_root /path/to/converted_visa \
  --image_size 448 \
  --n_shots 1 \
  --a_shots 1 \
  --num_learnable_proxies 25 \
  --num_seeds 3 \
  --eval_clf
```

This mode loads `n_<n>_a_<a>_i_best.pth` and reports image-level AUROC, AP, and maximum F1.

### Pixel-level anomaly localization

```bash
python test.py \
  --save_path ./outputs/bism_mvtec_to_visa_1 \
  --dataset VisA \
  --data_root /path/to/converted_visa \
  --image_size 448 \
  --n_shots 1 \
  --a_shots 1 \
  --num_learnable_proxies 25 \
  --num_seeds 3 \
  --eval_segm
```

This mode loads `n_<n>_a_<a>_p_best.pth` and reports pixel-level AUROC, AUPRO, and maximum F1.

Multiple shot settings can be evaluated in one invocation, for example `--n_shots 1 2 4`. Reference images are selected as deterministic, non-overlapping slices of the sorted normal training images for each seed. Therefore, every category should contain at least `max(n_shots) × num_seeds` normal reference images. Use `--just_seed <id>` to run a single seed.

## Evaluation outputs

For each shot configuration and checkpoint mode, evaluation writes a directory similar to:

```text
<result_root>/<experiment>/<dataset>/<n>-n_shot_<a>-a_shot_<mode>/
├── args.yaml
├── metrics_seed=0.json
├── metrics_seed=1.json
├── mean_std_metrics.json
├── time_measurements.csv
└── anomaly_maps/             # retained only when deletion is disabled
```

The detector also records patch scores, residual features, and query features below the corresponding `exp/*_records` directories for later analysis.

## Analysis and visualization

### Patch-score distributions

```bash
python exp/patch_score_histogram.py \
  --input exp/patch_score_records/<experiment>/<dataset>/<setting>/seed=0 \
  --categories pcb2 pcb3 pcb4
```

### Residual-feature PCA

```bash
python exp/residual_feature_scatter.py \
  --input exp/residual_feature_records/<experiment>/<dataset>/<setting>/seed=0 \
  --object bottle \
  --anomaly-type scratch
```

### Query-feature PCA

```bash
python exp/query_reference_feature_scatter.py \
  --input exp/query_reference_feature_records/<experiment>/<dataset>/<setting>/seed=0 \
  --object bottle \
  --anomaly-type scratch
```

### ROC comparison

```bash
python exp/roc_curve_image.py \
  --input-a /path/to/method_a_records \
  --input-b /path/to/method_b_records \
  --label-a BiSM \
  --label-b "Vanilla NN" \
  --output ./outputs/image_roc.pdf

python exp/roc_curve_pixel.py \
  --input-a /path/to/method_a_records \
  --input-b /path/to/method_b_records \
  --dataset-root /path/to/dataset \
  --label-a BiSM \
  --label-b "Vanilla NN" \
  --output ./outputs/pixel_roc.pdf
```

## Results

The following results are reported in the accompanying manuscript. All values are percentages. Image- and pixel-level results use checkpoints selected by validation image AUROC and pixel AUROC, respectively.

### MVTec AD

| Setting | Image AUROC | Image AP | Image F1-max | Pixel AUROC | Pixel AUPRO | Pixel F1-max |
|---|---:|---:|---:|---:|---:|---:|
| 1-shot | 95.1 | 97.3 | 94.8 | 95.8 | 92.7 | 55.6 |
| 2-shot | 96.6 | 98.1 | 96.0 | 95.9 | 92.7 | 56.7 |
| 4-shot | 97.0 | 98.4 | 96.4 | 96.2 | 93.3 | 58.3 |

### VisA

| Setting | Image AUROC | Image AP | Image F1-max | Pixel AUROC | Pixel AUPRO | Pixel F1-max |
|---|---:|---:|---:|---:|---:|---:|
| 1-shot | 90.0 | 90.0 | 86.6 | 97.6 | 91.7 | 41.0 |
| 2-shot | 91.0 | 90.9 | 87.2 | 97.6 | 92.1 | 42.1 |
| 4-shot | 92.1 | 91.9 | 88.2 | 97.6 | 92.1 | 42.1 |

### BraTS cross-domain evaluation

| Setting | Image AUROC | Pixel AUROC | Mean AUROC |
|---|---:|---:|---:|
| 1-shot | 84.0 | 97.0 | 90.5 |
| 2-shot | 85.8 | 97.3 | 91.6 |
| 4-shot | 88.2 | 97.4 | 92.8 |

Results may vary with hardware, software versions, reference-image selection, and random seeds.

## Repository structure

```text
BiSM/
├── train.py                       # episodic source-domain training
├── test.py                        # detection, localization, and evaluation
├── models/
│   ├── model.py                   # main BiSM implementation (NAGL class)
│   ├── adapter.py                 # feature adapter and FMNN loss
│   ├── attention_layer.py         # attention and positional encoding
│   └── model_as_*.py              # model variants used in experiments
├── utils/
│   ├── dataset.py                 # episodic few-shot dataset
│   ├── detection.py               # target-domain inference
│   ├── loss.py                    # focal and Dice losses
│   ├── metrics.py                 # training/validation metrics
│   ├── post_eval_process.py       # parallel benchmark evaluation
│   └── aggregate_seeds.py         # mean/std aggregation across seeds
├── pre_data/                      # MVTec AD and VisA metadata generation
├── exp/                           # score, feature, ROC, and heatmap analysis
├── re.txt                         # pinned experiment environment
└── *.sh                           # example Slurm commands
```

## Citation

If this repository is useful in your research, please cite:

```bibtex
@misc{wang2026bism,
  title  = {BiSM: Bi-Stream Modeling for Generalist Anomaly Detection with Original and Residual Representations},
  author = {Wang, Shaoxiong and Zhang, Hengmin and Li, Houyan and Ding, Yaqing and Wang, Bing and Du, Wenli},
  year   = {2026},
  note   = {Manuscript}
}
```

The citation entry will be updated after publication.

## Acknowledgements

BiSM builds on [DINOv2](https://github.com/facebookresearch/dinov2). Parts of the evaluation code follow the official MVTec AD evaluation protocol and related open-source anomaly-detection implementations. We thank their authors for making their work publicly available.

## License

A license file is not currently included in this repository. Please contact the authors before redistributing or using the code beyond research and evaluation.

