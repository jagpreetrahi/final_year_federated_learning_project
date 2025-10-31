from typing import Dict, List, Tuple

import torch


def average_weights(weight_sets: List[Dict[str, torch.Tensor]], weights: List[int] | None = None) -> Dict[str, torch.Tensor]:
	if not weight_sets:
		return {}
	keys = weight_sets[0].keys()
	if weights is None:
		weights = [1] * len(weight_sets)
	weights_t = torch.tensor(weights, dtype=torch.float32)
	weights_t = weights_t / weights_t.sum()
	avg: Dict[str, torch.Tensor] = {}
	for k in keys:
		stack = torch.stack([ws[k].float() for ws in weight_sets], dim=0)
		w = weights_t.view([-1] + [1] * (stack.ndim - 1))
		avg[k] = (stack * w).sum(dim=0)
	return avg


def to_device(state: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
	return {k: v.to(device) for k, v in state.items()}
