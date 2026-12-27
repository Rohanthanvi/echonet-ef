"""Step 2: turn an echo video into a model input.

  python step2_data.py --data_dir EchoNet-Dynamic
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LENGTH, PERIOD = 32, 2  # 32 frames, every 2nd one


def video_path(root, name):
    name = name if name.lower().endswith(".avi") else name + ".avi"
    return Path(root) / "Videos" / name


def load_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read video: {path}")
    # channels x frames x height x width
    return np.stack(frames).transpose(3, 0, 1, 2).astype(np.float32)


def sample_clip(video, start):
    c, t, h, w = video.shape
    need = start + (LENGTH - 1) * PERIOD + 1
    if t < need:  # pad short videos with empty frames
        video = np.concatenate([video, np.zeros((c, need - t, h, w), np.float32)], 1)
    return video[:, start + PERIOD * np.arange(LENGTH)]


def random_shift(clip, pad=12):
    c, t, h, w = clip.shape
    big = np.zeros((c, t, h + 2 * pad, w + 2 * pad), np.float32)
    big[:, :, pad:pad + h, pad:pad + w] = clip
    i, j = np.random.randint(0, 2 * pad + 1, size=2)
    return big[:, :, i:i + h, j:j + w]


class Echo(Dataset):
    """Training: one random clip. Otherwise: several evenly spaced clips."""

    def __init__(self, root, files, mean, std, train=False, n_clips=5):
        self.root, self.files = root, files.reset_index(drop=True)
        self.mean = np.array(mean, np.float32).reshape(3, 1, 1, 1)
        self.std = np.array(std, np.float32).reshape(3, 1, 1, 1)
        self.train, self.n_clips = train, n_clips

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        row = self.files.iloc[i]
        video = load_video(video_path(self.root, row.FileName))
        last = max(video.shape[1] - ((LENGTH - 1) * PERIOD + 1), 0)
        if self.train:
            x = random_shift(sample_clip(video, random.randint(0, last)))
        else:
            starts = np.linspace(0, last, self.n_clips).astype(int)
            x = np.stack([sample_clip(video, s) for s in starts])
        x = (x - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x)), np.float32(row.EF)


def channel_stats(root, files, n=128):
    """Mean and std of each colour channel, from a sample of training videos."""
    names = files.sample(min(n, len(files)), random_state=0).FileName
    pixels = np.concatenate(
        [load_video(video_path(root, f)).reshape(3, -1) for f in names], axis=1)
    return ([float(c.mean(dtype=np.float64)) for c in pixels],
            [float(c.std(dtype=np.float64)) for c in pixels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    root = ap.parse_args().data_dir

    files = pd.read_csv(Path(root) / "FileList.csv")
    train = files[files.Split.str.upper() == "TRAIN"]

    print("Computing mean and std (takes a moment)...")
    mean, std = channel_stats(root, train)
    Path("stats.json").write_text(json.dumps({"mean": mean, "std": std}))
    print("Mean:", np.round(mean, 1), " Std:", np.round(std, 1))

    row = train.iloc[0]
    video = load_video(video_path(root, row.FileName))
    print("\nFull video shape:", video.shape, "(channels, frames, height, width)")
    x, y = Echo(root, train, mean, std, train=True)[0]
    print("Training input:  ", tuple(x.shape), " target EF:", round(float(y), 1))
    x, _ = Echo(root, train, mean, std)[0]
    print("Test input:      ", tuple(x.shape), "(clips, channels, frames, height, width)")

    clip = sample_clip(video, 0)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, k in zip(axes.flat, range(0, LENGTH, 4)):
        ax.imshow(clip[:, k].transpose(1, 2, 0).astype(np.uint8))
        ax.set_title(f"clip frame {k}")
        ax.axis("off")
    fig.suptitle(f"EF = {row.EF:.1f}%")
    fig.savefig("sample_frames.png", dpi=120)
    print("\nSaved sample_frames.png and stats.json")


if __name__ == "__main__":
    main()