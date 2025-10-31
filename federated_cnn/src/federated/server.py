from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from .utils import average_weights
from .kmeans import federated_kmeans, ClientFeature


@dataclass
class TransformPolicy:
	mean: List[float]
	std: List[float]


class FederatedServer:
	def __init__(
		self,
		global_model: nn.Module,
		device: torch.device,
		use_transform_sharing: bool = True,
		use_fed_kmeans: bool = False,
		clusters_k: int = 3,
	):
		self.global_model = global_model
		self.device = device
		self.use_transform_sharing = use_transform_sharing
		self.use_fed_kmeans = use_fed_kmeans
		self.clusters_k = clusters_k

	def aggregate_transform_policies(self, client_policies: List[TransformPolicy]) -> TransformPolicy:
		means = np.array([p.mean for p in client_policies], dtype=np.float64)
		stds = np.array([p.std for p in client_policies], dtype=np.float64)
		return TransformPolicy(mean=means.mean(axis=0).tolist(), std=stds.mean(axis=0).tolist())

	def broadcast_weights(self, clients) -> None:
		state = {k: v.detach().cpu() for k, v in self.global_model.state_dict().items()}
		for c in clients:
			c.set_weights(state)

	def cluster_clients(self, client_policies: Dict[int, TransformPolicy]) -> Dict[int, int]:
		features = []
		for cid, pol in client_policies.items():
			vec = np.array(pol.mean + pol.std, dtype=np.float32)
			features.append(ClientFeature(client_id=cid, vector=vec))
		return federated_kmeans(features, k=self.clusters_k)

	def aggregate_models(self, client_weights: Dict[int, Dict[str, torch.Tensor]], client_sizes: Dict[int, int]) -> Dict[str, torch.Tensor]:
		order = sorted(client_weights.keys())
		weights = [client_weights[cid] for cid in order]
		sizes = [client_sizes[cid] for cid in order]
		return average_weights(weights, sizes)

	def aggregate_clustered(self, clusters: Dict[int, int], client_weights: Dict[int, Dict[str, torch.Tensor]], client_sizes: Dict[int, int]) -> Dict[str, torch.Tensor]:
		# Aggregate per cluster, then average cluster models weighted by cluster size
		cluster_to_clients: Dict[int, List[int]] = {}
		for cid, g in clusters.items():
			cluster_to_clients.setdefault(g, []).append(cid)
		cluster_models: List[Dict[str, torch.Tensor]] = []
		cluster_sizes: List[int] = []
		for g, members in cluster_to_clients.items():
			w = [client_weights[cid] for cid in members]
			s = [client_sizes[cid] for cid in members]
			cluster_models.append(average_weights(w, s))
			cluster_sizes.append(sum(s))
		return average_weights(cluster_models, cluster_sizes)

	def update_global(self, new_state: Dict[str, torch.Tensor]) -> None:
		state = self.global_model.state_dict()
		for k in state.keys():
			if k in new_state:
				state[k] = new_state[k].to(self.device)
		self.global_model.load_state_dict(state)
