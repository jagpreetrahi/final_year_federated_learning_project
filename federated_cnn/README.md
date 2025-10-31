# Federated CNN with Federated K-Means and Transformation Parameter Sharing

This project demonstrates federated learning for image classification using a CNN as the global model, federated k-means for client clustering, and a novelty: transformation parameter sharing (clients share statistics of their data transformations instead of any raw or synthetic data) to reduce domain shift.

## Features
- CNN classifier (PyTorch) as the global model
- Federated averaging (FedAvg)
- Federated k-means clustering of clients based on transformation statistics
- Transformation parameter sharing: clients compute per-channel mean/std and augmentation stats; server aggregates and broadcasts a unified policy
- Simulation-friendly: single machine multi-client simulation
- Metrics: accuracy, loss, per-round logs; baseline vs novel method comparison

## Setup

1. Python 3.10/3.11 recommended.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare a dataset directory from Kaggle with class-subfolder structure like `ImageFolder`:

```
DATASET_ROOT/
  class_a/
    img1.jpg
    ...
  class_b/
    ...
```

If your Kaggle dataset is packaged differently, point to the unpacked folder via `--data_root`.

Optionally, you can use the helper to download from Kaggle if you have `kaggle.json` configured:

```bash
python -m src.data.kaggle_download --dataset "<kaggle-dataset-slug>" --target_dir ./data/my_dataset
```

## Quickstart

Baseline FedAvg:
```bash
python -m src.experiments.run_fed_experiment \
  --data_root ./data/my_dataset \
  --num_clients 10 \
  --rounds 5 \
  --use_transform_sharing false \
  --use_fed_kmeans false
```

Novel method (transform sharing + federated k-means):
```bash
python -m src.experiments.run_fed_experiment \
  --data_root ./data/my_dataset \
  --num_clients 10 \
  --rounds 5 \
  --use_transform_sharing true \
  --use_fed_kmeans true
```

Compare results: the script prints and saves per-round accuracy/loss to `outputs/` for side-by-side comparison.

## Notes
- This repo is self-contained and uses only statistics (means/stds) to define and share transformation parameters. No raw data leaves clients.
- Federated k-means clusters clients by their transformation statistics; cluster aggregates are computed and then combined into the global model.

## License
MIT
