"""Step 1: look at the data before building any model.

  python step1_explore.py --data_dir /path/EchoNet-Dynamic
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
root = Path(ap.parse_args().data_dir)

files = pd.read_csv(root / "FileList.csv")
files["Split"] = files.Split.str.upper()

print("Videos per split:")
print(files.Split.value_counts().to_string())

print("\nEjection fraction (%):")
print(files.EF.describe().round(1).to_string())

# Baseline: always predict the training average
mean_ef = files[files.Split == "TRAIN"].EF.mean()
val = files[files.Split == "VAL"]
print(f"\nTraining average EF: {mean_ef:.1f}")
print(f"Baseline validation MAE: {(val.EF - mean_ef).abs().mean():.2f} points")

# Check that the videos listed in the CSV exist
names = [n if n.lower().endswith(".avi") else n + ".avi" for n in files.FileName]
missing = sum(not (root / "Videos" / n).exists() for n in names)
print(f"Missing videos: {missing}")

files.EF.hist(bins=40)
plt.xlabel("Ejection fraction (%)")
plt.ylabel("Number of videos")
plt.title("Distribution of EF")
plt.savefig("ef_distribution.png", dpi=120)
print("Saved ef_distribution.png")