from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class ClientFeature:
	client_id: int
	vector: np.ndarray


def _init_centroids(features: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
	idx = rng.choice(len(features), size=k, replace=False)
	return features[idx]


def _assign(features: np.ndarray, centroids: np.ndarray) -> np.ndarray:
	dists = ((features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
	return dists.argmin(axis=1)


def _update(features: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
	centroids = []
	for c in range(k):
		mask = labels == c
		if mask.any():
			centroids.append(features[mask].mean(axis=0))
		else:
			centroids.append(np.zeros(features.shape[1]))
	return np.stack(centroids, axis=0)


def federated_kmeans(client_features: List[ClientFeature], k: int, max_iters: int = 20, seed: int = 42) -> Dict[int, int]:
	features = np.stack([cf.vector for cf in client_features], axis=0)
	rng = np.random.default_rng(seed)
	centroids = _init_centroids(features, k, rng)
	labels = _assign(features, centroids)
	for _ in range(max_iters):
		new_centroids = _update(features, labels, k)
		new_labels = _assign(features, new_centroids)
		if np.array_equal(new_labels, labels):
			break
		centroids, labels = new_centroids, new_labels
	return {cf.client_id: int(lbl) for cf, lbl in zip(client_features, labels)}
