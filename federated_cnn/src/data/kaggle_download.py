import argparse
import os
import subprocess


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", type=str, required=True, help="Kaggle dataset slug, e.g., 'alxmamaev/flowers-recognition'")
	parser.add_argument("--target_dir", type=str, required=True, help="Directory to download and extract to")
	args = parser.parse_args()

	os.makedirs(args.target_dir, exist_ok=True)
	# Requires kaggle CLI configured with kaggle.json
	subprocess.check_call(["kaggle", "datasets", "download", "-d", args.dataset, "-p", args.target_dir, "--unzip"]) 
	print(f"Downloaded to {args.target_dir}. If structure differs, point --data_root to proper folder.")


if __name__ == "__main__":
	main()
