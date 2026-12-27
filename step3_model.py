"""Step 3: build the model and pass two real videos through it.

  python step3_model.py --data_dir EchoNet-Dynamic
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torchvision

from step2_data import Echo


def build_model(start_value=55.8, pretrained=True):
    """R(2+1)D-18 pretrained on action videos, with one output: EF."""
    weights = "KINETICS400_V1" if pretrained else None
    model = torchvision.models.video.r2plus1d_18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)  # 400 classes -> 1 number
    torch.nn.init.constant_(model.fc.bias, start_value)  # start near the average EF
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    root = ap.parse_args().data_dir

    files = pd.read_csv(Path(root) / "FileList.csv")
    train = files[files.Split.str.upper() == "TRAIN"]
    stats = json.loads(Path("stats.json").read_text())  # made in step 2

    model = build_model(train.EF.mean())
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total / 1e6:.1f} million")

    data = Echo(root, train, stats["mean"], stats["std"], train=True)
    x = torch.stack([data[0][0], data[1][0]])  # a batch of 2 clips
    y = [data[0][1], data[1][1]]

    model.eval()
    with torch.no_grad():
        out = model(x).squeeze(1)

    print("Input shape: ", tuple(x.shape), "(batch, channels, frames, height, width)")
    print("Output shape:", tuple(out.shape), "(one EF per video)")
    for pred, true in zip(out.tolist(), y):
        print(f"  predicted {pred:5.1f}   actual {float(true):5.1f}")


if __name__ == "__main__":
    main()