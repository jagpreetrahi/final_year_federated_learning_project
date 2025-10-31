from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader


@dataclass
class ClientTransformStats:
	mean: list
	std: list


class FederatedClient:
	def __init__(
		self,
		client_id: int,
		model: nn.Module,
		train_loader: DataLoader,
		val_loader: DataLoader,
		device: torch.device,
		lr: float = 1e-3,
		weight_decay: float = 0.0,
	):
		self.client_id = client_id
		self.model = model
		self.train_loader = train_loader
		self.val_loader = val_loader
		self.device = device
		self.criterion = nn.CrossEntropyLoss()
		self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

	def compute_transform_stats(self) -> ClientTransformStats:
		# Placeholder; server will aggregate per-client stats externally
		return ClientTransformStats(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])

	def train_one_epoch(self) -> Tuple[float, float]:
		self.model.train()
		total_loss = 0.0
		total_correct = 0
		total = 0
		for images, labels in self.train_loader:
			images = images.to(self.device)
			labels = labels.to(self.device)

			self.optimizer.zero_grad()
			outputs = self.model(images)
			loss = self.criterion(outputs, labels)
			loss.backward()
			self.optimizer.step()

			total_loss += loss.item() * labels.size(0)
			preds = outputs.argmax(dim=1)
			total_correct += (preds == labels).sum().item()
			total += labels.size(0)
		return total_loss / max(total, 1), total_correct / max(total, 1)

	@torch.no_grad()
	def evaluate(self) -> Tuple[float, float]:
		self.model.eval()
		total_loss = 0.0
		total_correct = 0
		total = 0
		for images, labels in self.val_loader:
			images = images.to(self.device)
			labels = labels.to(self.device)
			outputs = self.model(images)
			loss = self.criterion(outputs, labels)
			total_loss += loss.item() * labels.size(0)
			preds = outputs.argmax(dim=1)
			total_correct += (preds == labels).sum().item()
			total += labels.size(0)
		return total_loss / max(total, 1), total_correct / max(total, 1)

	def get_weights(self) -> Dict[str, torch.Tensor]:
		return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

	def set_weights(self, weights: Dict[str, torch.Tensor]):
		state = self.model.state_dict()
		for k in state.keys():
			if k in weights:
				state[k] = weights[k].to(self.device)
		self.model.load_state_dict(state)
