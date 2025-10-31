import os
from typing import Dict, List, Tuple

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def build_transforms(img_size: int, normalize_mean=None, normalize_std=None, augment: bool = True):
	normalize_mean = normalize_mean if normalize_mean is not None else [0.485, 0.456, 0.406]
	normalize_std = normalize_std if normalize_std is not None else [0.229, 0.224, 0.225]

	aug = []
	if augment:
		aug.extend([
			transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
			transforms.RandomHorizontalFlip(),
			transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
		])
	else:
		aug.append(transforms.Resize((img_size, img_size)))

	aug.extend([
		transforms.ToTensor(),
		transforms.Normalize(mean=normalize_mean, std=normalize_std),
	])
	return transforms.Compose(aug)


def load_imagefolder(data_root: str) -> datasets.ImageFolder:
	if not os.path.isdir(data_root):
		raise FileNotFoundError(f"Data root not found: {data_root}")
	return datasets.ImageFolder(data_root)


def split_indices(num_items: int, num_splits: int, seed: int = 42) -> List[np.ndarray]:
	rng = np.random.default_rng(seed)
	indices = np.arange(num_items)
	rng.shuffle(indices)
	return np.array_split(indices, num_splits)


def make_client_loaders(
	data_root: str,
	num_clients: int,
	batch_size: int,
	img_size: int,
	global_norm: Tuple[List[float], List[float]] | None = None,
	seed: int = 42,
) -> Tuple[Dict[int, DataLoader], Dict[int, DataLoader], int]:
	ds = load_imagefolder(data_root)
	num_classes = len(ds.classes)

	client_indices = split_indices(len(ds), num_clients, seed)

	client_train_loaders: Dict[int, DataLoader] = {}
	client_val_loaders: Dict[int, DataLoader] = {}

	for cid, idxs in enumerate(client_indices):
		# 80/20 split per client
		n = len(idxs)
		split = int(0.8 * n)
		train_idx = idxs[:split]
		val_idx = idxs[split:]

		# Each client initially normalizes with its local stats; server may broadcast global later
		if global_norm is None:
			mean, std = compute_per_channel_stats(ds, train_idx)
		else:
			mean, std = global_norm

		train_tf = build_transforms(img_size, normalize_mean=mean, normalize_std=std, augment=True)
		val_tf = build_transforms(img_size, normalize_mean=mean, normalize_std=std, augment=False)

		ds_train = datasets.ImageFolder(ds.root, transform=train_tf)
		ds_val = datasets.ImageFolder(ds.root, transform=val_tf)

		client_train_loaders[cid] = DataLoader(Subset(ds_train, train_idx), batch_size=batch_size, shuffle=True, num_workers=2)
		client_val_loaders[cid] = DataLoader(Subset(ds_val, val_idx), batch_size=batch_size, shuffle=False, num_workers=2)

	return client_train_loaders, client_val_loaders, num_classes


def compute_per_channel_stats(ds: datasets.ImageFolder, indices: np.ndarray, sample_max: int = 1024):
	# Estimate per-channel mean/std from a subset
	taken = indices[: min(len(indices), sample_max)]
	sums = np.zeros(3, dtype=np.float64)
	sums_sq = np.zeros(3, dtype=np.float64)
	count = 0
	for i in taken:
		img, _ = ds[i]
		arr = np.asarray(img)
		if arr.ndim == 2:
			arr = np.stack([arr] * 3, axis=-1)
		arr = arr / 255.0
		sums += arr.mean(axis=(0, 1))
		sums_sq += (arr ** 2).mean(axis=(0, 1))
		count += 1
	mean = (sums / max(count, 1)).tolist()
	var = (sums_sq / max(count, 1)) - np.square(mean)
	std = np.sqrt(np.maximum(var, 1e-6)).tolist()
	return mean, std
