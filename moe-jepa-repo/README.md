# MoE-JEPA

Implementation code, split coordinates (seeds 0-4) and overlap-audit code for

> **Internal Generalist–Specialist Organization in a Compact Network: Context-Routed Sparsely Gated
> Experts With Latent Prediction for Hyperspectral and LiDAR/SAR Land-Cover Classification**

## Setup

```bash
pip install -r requirements.txt
```

The datasets are not included. Arrange them as:

```
data/                        # or set MOEJEPA_DATA / pass --data_root
  data_augsburg/    HSI_data.mat  LiDAR_data.mat  SAR_data.mat  All_Label.mat
  data_Houston2013/ HSI_data.mat  LiDAR_data.mat                All_Label.mat
  data_trento/      HSI_data.mat  LiDAR_data.mat                All_Label.mat
```

## Usage

```bash
# train and evaluate: dataset Augsburg | Houston2013 | Trento, split random | disjoint, seed 0-4
python train.py --dataset Trento --split disjoint --seed 0

# audit overlap between train, validation and test windows
python scripts/overlap_audit.py

# regenerate the split coordinates
python scripts/make_splits.py
```

## Split coordinates

`splits/<random|disjoint>/<dataset>/seed<0-4>.csv.gz`: one line per labelled pixel, `row,col,split`
(0-based; `split` is `train`, `val`, `test` or `discarded`).
