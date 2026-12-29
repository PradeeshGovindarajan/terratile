import argparse
import csv
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

LABELS = ("Forest", "Highway", "Urban residential", "River")
MODEL = Path(__file__).with_name("trees.npz")


def features(image):
    if image.size != (64, 64):
        raise ValueError("Expected a 64 x 64 RGB satellite tile")
    x = np.asarray(image.convert("RGB"), dtype=np.float32)
    z = np.dstack((x, x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 1]))
    out = [
        np.percentile(z, [1, 10, 25, 50, 75, 90, 99], axis=(0, 1)).ravel(),
        z.std((0, 1)),
    ]
    for step in (1, 2, 4, 8):
        a = z.reshape(64 // step, step, 64 // step, step, 5).mean((1, 3))
        d = np.concatenate([np.abs(np.diff(a, axis=i)).reshape(-1, 5) for i in (0, 1)])
        out.extend([d.mean(0), d.std(0), a.std((0, 1))])
        gray = a[:, :, :3].mean(2)
        gy, gx = np.gradient(gray)
        strength = np.hypot(gx, gy)
        bins = (np.arctan2(gy, gx) * 12 / np.pi).astype(int) % 12
        hist = np.bincount(bins.ravel(), weights=strength.ravel(), minlength=12)
        out.append(np.sort(hist) / (hist.sum() + 1e-9))
    return np.concatenate(out).astype(np.float32)


def load():
    with np.load(MODEL, allow_pickle=False) as data:
        return dict(data)


def predict(x, m):
    node = m["roots"].copy()
    while True:
        active = m["left"][node] >= 0
        if not active.any():
            return m["prob"][node].mean(0)
        n = node[active]
        node[active] = np.where(
            x[m["feature"][n]] <= m["threshold"][n], m["left"][n], m["right"][n]
        )


def main():
    parser = argparse.ArgumentParser(description="Score 64x64 satellite tiles")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--sort", type=Path, help="Copy tiles into a new directory")
    args = parser.parse_args()
    paths = sorted(
        p
        for p in args.folder.iterdir()
        if p.is_file()
        and not p.is_symlink()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        parser.error("No JPEG or PNG tiles")
    model = load()
    if args.out.exists():
        parser.error("Choose a new CSV path")
    if args.sort:
        args.sort.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "prediction", "score", "review"])
        for p in paths:
            category = "Invalid"
            try:
                with Image.open(p) as im:
                    scores = predict(features(im), model)
                score = float(scores.max())
                category = "Review" if score < 0.65 else LABELS[scores.argmax()]
                writer.writerow(
                    [p.name, LABELS[scores.argmax()], round(score, 4), score < 0.65]
                )
            except (ValueError, OSError, Image.DecompressionBombError):
                writer.writerow([p.name, "invalid", "", True])
            if args.sort:
                dest = args.sort / category
                dest.mkdir(exist_ok=True)
                shutil.copyfile(p, dest / p.name)
    print(f"{len(paths)} files in {perf_counter() - start:.3f}s → {args.out}")


if __name__ == "__main__":
    main()
