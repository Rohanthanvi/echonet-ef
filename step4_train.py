"""Step 4: train the model. Run the same command again to resume.

Trial: python step4_train.py --data_dir EchoNet-Dynamic --out runs/trial --limit 32 --epochs 2
Full:  python step4_train.py --data_dir EchoNet-Dynamic --out runs/full
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from step2_data import Echo
from step3_model import build_model


@torch.no_grad()
def predict(model, loader, device):
    """Average the predictions of several clips for each video."""
    model.eval()
    preds, targets = [], []
    for x, y in loader:  # x: 1, clips, channels, frames, height, width
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x[0].to(device))
        preds.append(out.float().mean().item())
        targets.append(y.item())
    return np.array(targets), np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="runs/full")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="videos per split, 0 = all")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = pd.read_csv(Path(args.data_dir) / "FileList.csv")
    train = files[files.Split.str.upper() == "TRAIN"]
    val = files[files.Split.str.upper() == "VAL"]
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)
    stats = json.loads(Path("stats.json").read_text())

    train_loader = DataLoader(
        Echo(args.data_dir, train, stats["mean"], stats["std"], train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        drop_last=True)
    val_loader = DataLoader(
        Echo(args.data_dir, val, stats["mean"], stats["std"]),
        batch_size=1, num_workers=args.workers)

    model = build_model(train.EF.mean()).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best = 0, float("inf")

    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"Resuming at epoch {start + 1}")

    for epoch in range(start, args.epochs):
        model.train()
        total, seen = 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = torch.nn.functional.mse_loss(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            seen += len(y)
            print(f"\repoch {epoch + 1}: batch {step}/{len(train_loader)}", end="")
        sched.step()

        y_true, y_pred = predict(model, val_loader, device)
        mae = float(np.abs(y_true - y_pred).mean())
        print(f"\repoch {epoch + 1}/{args.epochs}  train MSE {total / seen:.1f}  val MAE {mae:.2f}")

        if mae < best:
            best = mae
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best}, last)


if __name__ == "__main__":
    main()