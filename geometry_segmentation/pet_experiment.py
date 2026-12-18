"""Run a reproducible, short CPU experiment on Oxford-IIIT Pet."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from torch import nn
from torch.utils.data import DataLoader

from geometry_segmentation.metrics import mask_dice, mask_iou
from geometry_segmentation.model import TinySegmenter
from geometry_segmentation.pet_data import PetDataset


def run(root, output_dir):
    torch.set_num_threads(2)
    torch.manual_seed(2029)
    train = PetDataset(root, "trainval", count=512, seed=2031)
    test = PetDataset(root, "test", count=128, seed=2032)
    assert set(train.ids).isdisjoint(test.ids)

    # Decode once so the timed training loop measures model training.
    train_samples = [train[index] for index in range(len(train))]
    test_samples = [test[index] for index in range(len(test))]
    train_loader = DataLoader(train_samples, batch_size=16, shuffle=True,
                              generator=torch.Generator().manual_seed(2030))
    test_loader = DataLoader(test_samples, batch_size=16)
    model = TinySegmenter()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    epochs = 8
    losses = []
    start = perf_counter()
    for epoch in range(epochs):
        model.train()
        loss_sum, valid_count = 0.0, 0
        for images, targets, valid, _ in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            assert logits.shape == targets.shape == valid.shape
            pixel_loss = criterion(logits, targets)[valid]
            loss = pixel_loss.mean()
            loss.backward()
            optimizer.step()
            loss_sum += pixel_loss.detach().sum().item()
            valid_count += pixel_loss.numel()
        losses.append(loss_sum / valid_count)
        print(f"Epoch {epoch + 1}/{epochs}: BCE={losses[-1]:.4f}", flush=True)
    duration = perf_counter() - start

    model.eval()
    examples = []
    with torch.inference_mode():
        for images, targets, valid_masks, names in test_loader:
            predictions = model(images).sigmoid() >= 0.5
            for image, target, valid, pred, name in zip(images, targets, valid_masks, predictions, names):
                # Ignored pixels contribute to neither intersection nor union.
                valid_target = target.bool() & valid
                valid_pred = pred & valid
                examples.append((mask_iou(valid_pred, valid_target),
                                 mask_dice(valid_pred, valid_target),
                                 image, target, valid, pred, name))

    # A low-scoring example alongside the minimum helps identify unusual labels.
    examples.sort(key=lambda row: row[0])
    selected = [examples[-1], examples[len(examples) // 10], examples[0]]
    scores = {
        "training_samples": len(train),
        "test_samples": len(test),
        "train_seed": 2031,
        "test_seed": 2032,
        "epochs": epochs,
        "image_size": train.size,
        "training_seconds": round(duration, 2),
        "training_bce": [round(value, 4) for value in losses],
        "mean_iou": round(mean(row[0] for row in examples), 4),
        "mean_dice": round(mean(row[1] for row in examples), 4),
        "best_image": selected[0][-1],
        "worst_image": selected[-1][-1],
        "examples": [
            {"name": row[-1], "iou": round(row[0], 4), "dice": round(row[1], 4)}
            for row in selected
        ],
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pet_results.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")

    plot_examples(selected, output_dir / "pet_predictions.png")
    print(json.dumps(scores, indent=2), flush=True)


def plot_examples(selected, destination):
    missed = (1, 0.55, 0.15)
    extra = (0.2, 0.6, 1)
    gray = (0.5, 0.5, 0.5)
    fig, axes = plt.subplots(len(selected), 4, figsize=(10, 8.4), layout="constrained")
    for axes_row, row in zip(axes, selected):
        iou, dice, image, target, valid, pred, name = row
        truth = target[0].numpy().copy()
        display_pred = pred[0].float().numpy().copy()
        ignored = ~valid[0].numpy()
        truth[ignored] = 0.5
        display_pred[ignored] = 0.5
        errors = image.permute(1, 2, 0).numpy().copy() * 0.5
        errors[(target[0].bool() & ~pred[0] & valid[0]).numpy()] = missed
        errors[(~target[0].bool() & pred[0] & valid[0]).numpy()] = extra
        errors[ignored] = gray
        for ax, panel, title in zip(axes_row, (image.permute(1, 2, 0), truth, display_pred, errors),
                                    (name, "Ground truth", "Prediction", f"IoU {iou:.3f} | Dice {dice:.3f}")):
            ax.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.legend(handles=[Patch(color=missed, label="Missed foreground"),
                        Patch(color=extra, label="False foreground"),
                        Patch(color=gray, label="Ignored pixels")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory containing images/ and annotations/")
    parser.add_argument("--output", help="results directory; defaults to results/ under the dataset directory")
    args = parser.parse_args()
    run(args.data, args.output or Path(args.data) / "results")
