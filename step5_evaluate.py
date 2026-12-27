"""Step 5: test best.pt on unseen patients and see where it fails."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(y, p, train_mean, out):
    err = np.abs(p - y)
    r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    boot = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(2000)]
    low, high = np.percentile(boot, [2.5, 97.5])

    print(f"Test videos:  {len(y)}")
    print(f"MAE:          {err.mean():.2f}  (95% CI {low:.2f} to {high:.2f})")
    print(f"RMSE:         {np.sqrt(((p - y) ** 2).mean()):.2f}")
    print(f"R2:           {r2:.3f}")
    print(f"Baseline MAE: {np.abs(y - train_mean).mean():.2f}")

    print("\nBy true EF:")
    groups = {"40 or below": y <= 40, "above 40, below 50": (y > 40) & (y < 50),
              "50 or above": y >= 50}
    for name, m in groups.items():
        if m.any():
            print(f"  {name:20s} n={m.sum():4d}  MAE {err[m].mean():.2f}  "
                  f"mean (predicted - true) {(p[m] - y[m]).mean():+.2f}")
    weak = y <= 40
    if weak.any():
        print(f"\nWeak hearts (EF 40 or below) also predicted 40 or below: "
              f"{(p[weak] <= 40).sum()} of {weak.sum()}")

    plt.figure(figsize=(5, 5))
    plt.scatter(y, p, s=6, alpha=0.4)
    plt.plot([0, 100], [0, 100], "k--")
    plt.xlabel("True EF (%)")
    plt.ylabel("Predicted EF (%)")
    plt.title(f"Test set: MAE {err.mean():.2f}")
    plt.savefig(out / "test_scatter.png", dpi=120)


def main():
    import torch
    from torch.utils.data import DataLoader
    from step2_data import Echo
    from step3_model import build_model
    from step4_train import predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = pd.read_csv(Path(args.data_dir) / "FileList.csv")
    split = files.Split.str.upper()
    test = files[split == "TEST"]
    stats = json.loads(Path("stats.json").read_text())

    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    loader = DataLoader(Echo(args.data_dir, test, stats["mean"], stats["std"]),
                        batch_size=1, num_workers=4 if device.type == "cuda" else 0)
    y, p = predict(model, loader, device)

    out = Path("results")
    out.mkdir(exist_ok=True)
    pd.DataFrame({"FileName": test.FileName.values, "EF": y,
                  "Predicted": p}).to_csv(out / "test_predictions.csv", index=False)
    report(y, p, files[split == "TRAIN"].EF.mean(), out)


if __name__ == "__main__":
    main()
