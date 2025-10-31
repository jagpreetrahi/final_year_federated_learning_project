import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]
from tqdm import tqdm  # pyright: ignore[reportMissingModuleSource]

from src.data.dataset import make_client_loaders, compute_per_channel_stats
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer, TransformPolicy
from src.models.cnn import build_model


def parse_args():
	p = argparse.ArgumentParser()
	p.add_argument("--data_root", type=str, required=True)
	p.add_argument("--num_clients", type=int, default=10)
	p.add_argument("--rounds", type=int, default=5)
	p.add_argument("--epochs_per_round", type=int, default=1)
	p.add_argument("--batch_size", type=int, default=32)
	p.add_argument("--img_size", type=int, default=128)
	p.add_argument("--backbone", type=str, default="simple", choices=["simple", "resnet18"])
	p.add_argument("--lr", type=float, default=1e-3)
	p.add_argument("--weight_decay", type=float, default=0.0)
	p.add_argument("--use_transform_sharing", type=lambda x: x.lower() == "true", default=True)
	p.add_argument("--use_fed_kmeans", type=lambda x: x.lower() == "true", default=False)
	p.add_argument("--clusters_k", type=int, default=3)
	p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
	p.add_argument("--out_dir", type=str, default="outputs")
	return p.parse_args()


def build_clients(args, global_norm=None):
	train_loaders, val_loaders, num_classes = make_client_loaders(
		data_root=args.data_root,
		num_clients=args.num_clients,
		batch_size=args.batch_size,
		img_size=args.img_size,
		global_norm=global_norm,
	)
	clients = []
	for cid in range(args.num_clients):
		model = build_model(num_classes, backbone=args.backbone).to(args.device)
		client = FederatedClient(
			client_id=cid,
			model=model,
			train_loader=train_loaders[cid],
			val_loader=val_loaders[cid],
			device=torch.device(args.device),
			lr=args.lr,
			weight_decay=args.weight_decay,
		)
		clients.append(client)
	return clients, num_classes


def estimate_client_policies(args) -> Dict[int, TransformPolicy]:
	# Recompute per-client normalization stats from underlying dataset splits
	train_loaders, _, _ = make_client_loaders(
		data_root=args.data_root,
		num_clients=args.num_clients,
		batch_size=args.batch_size,
		img_size=args.img_size,
		global_norm=None,
	)
	# The make_client_loaders computed stats internally to build transforms; we recompute from indices
	# by peeking into Subset indices stored in sampler (not directly exposed). For simplicity, re-load dataset and recompute.
	from torchvision import datasets  # pyright: ignore[reportMissingImports]
	base_ds = datasets.ImageFolder(args.data_root)
	client_indices = np.array_split(np.arange(len(base_ds)), args.num_clients)
	policies: Dict[int, TransformPolicy] = {}
	for cid, idxs in enumerate(client_indices):
		mean, std = compute_per_channel_stats(base_ds, idxs)
		policies[cid] = TransformPolicy(mean=mean, std=std)
	return policies


def run_round(server: FederatedServer, clients: List[FederatedClient], epochs: int) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, int], Dict[int, Tuple[float, float]]]:
	client_weights: Dict[int, Dict[str, torch.Tensor]] = {}
	client_sizes: Dict[int, int] = {}
	client_metrics: Dict[int, Tuple[float, float]] = {}
	for c in clients:
		for _ in range(epochs):
			c.train_one_epoch()
		val_loss, val_acc = c.evaluate()
		client_metrics[c.client_id] = (val_loss, val_acc)
		client_weights[c.client_id] = c.get_weights()
		client_sizes[c.client_id] = len(c.train_loader.dataset)
	return client_weights, client_sizes, client_metrics


def main():
	args = parse_args()
	os.makedirs(args.out_dir, exist_ok=True)

	# Optional transform sharing initialization
	global_norm = None
	agg_policy_init = None
	if args.use_transform_sharing:
		policies = estimate_client_policies(args)
		server_dummy = FederatedServer(global_model=build_model(2), device=torch.device("cpu"))
		agg_policy = server_dummy.aggregate_transform_policies(list(policies.values()))
		agg_policy_init = agg_policy
		global_norm = (agg_policy.mean, agg_policy.std)

	clients, num_classes = build_clients(args, global_norm=global_norm)
	server = FederatedServer(
		global_model=build_model(num_classes, backbone=args.backbone).to(args.device),
		device=torch.device(args.device),
		use_transform_sharing=args.use_transform_sharing,
		use_fed_kmeans=args.use_fed_kmeans,
		clusters_k=args.clusters_k,
	)

	# Initialize clients with global weights
	server.broadcast_weights(clients)

	history = []
	for rnd in range(1, args.rounds + 1):
		client_weights, client_sizes, client_metrics = run_round(server, clients, epochs=args.epochs_per_round)

		clusters = None
		agg_round_policy = None
		if args.use_transform_sharing:
			policies = estimate_client_policies(args)
			agg_round_policy = server.aggregate_transform_policies(list(policies.values()))
			if args.use_fed_kmeans:
				clusters = server.cluster_clients(policies)
				new_global = server.aggregate_clustered(clusters, client_weights, client_sizes)
			else:
				new_global = server.aggregate_models(client_weights, client_sizes)
		else:
			new_global = server.aggregate_models(client_weights, client_sizes)

		server.update_global(new_global)
		server.broadcast_weights(clients)

		# Aggregate metrics
		val_losses = [m[0] for m in client_metrics.values()]
		val_accs = [m[1] for m in client_metrics.values()]
		row = {
			"round": rnd,
			"val_loss_mean": float(np.mean(val_losses)),
			"val_acc_mean": float(np.mean(val_accs)),
			"val_acc_std": float(np.std(val_accs)),
		}
		if agg_round_policy is not None:
			# Log aggregated transform statistics (RGB channels)
			row.update({
				"agg_mean_r": float(agg_round_policy.mean[0]),
				"agg_mean_g": float(agg_round_policy.mean[1]),
				"agg_mean_b": float(agg_round_policy.mean[2]),
				"agg_std_r": float(agg_round_policy.std[0]),
				"agg_std_g": float(agg_round_policy.std[1]),
				"agg_std_b": float(agg_round_policy.std[2]),
			})
		history.append(row)
		print(f"Round {rnd}: val_acc_mean={row['val_acc_mean']:.4f} val_loss_mean={row['val_loss_mean']:.4f}")

		# Save cluster assignments per round if available
		if clusters is not None:
			clusters_rows = [{"client_id": int(cid), "cluster": int(cl)} for cid, cl in clusters.items()]
			pd.DataFrame(clusters_rows).to_csv(Path(args.out_dir) / f"clusters_round_{rnd}.csv", index=False)

	# Save metrics
	mode = ("baseline" if not args.use_transform_sharing and not args.use_fed_kmeans else
			"transform_share" if args.use_transform_sharing and not args.use_fed_kmeans else
			"kmeans_transform_share" if args.use_transform_sharing and args.use_fed_kmeans else
			"kmeans_only")
	out_csv = Path(args.out_dir) / f"results_{mode}.csv"
	pd.DataFrame(history).to_csv(out_csv, index=False)
	print(f"Saved results to {out_csv}")


if __name__ == "__main__":
	main()
