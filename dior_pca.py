"""Visualize DINOv3 SAT-493M patch tokens on DIOR with three-component PCA.

Run python dior_pca.py for the default examples, or pass --ids 10463 09601.
Each scene gets its own PCA basis. A shared fit also makes colors comparable
across the chosen scenes. No training checkpoint or labels are required.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from torchvision.transforms.functional import to_tensor
from transformers import AutoModel

from distill import DEFAULT_DATA, SAT_TEACHER, Teacher, teacher_input


def project_rgb(tokens):
    """Center N x D patch vectors and project onto the top three covariance axes."""
    mean = tokens.mean(0)
    centered = tokens - mean
    covariance = centered.T @ centered / (len(tokens) - 1)
    values, axes = torch.linalg.eigh(covariance)
    basis = axes[:, -3:].flip(1)  # D x 3, highest variance first
    # Resolve the arbitrary sign of each component for repeatable colors.
    pivots = basis.abs().argmax(0)
    basis *= basis[pivots, torch.arange(3)].sign()
    scores = centered @ basis
    low, high = torch.quantile(scores, torch.tensor([0.01, 0.99]), dim=0)
    rgb = ((scores - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)
    ratio = values[-3:].flip(0) / values.sum().clamp_min(1e-8)
    params = dict(mean=mean, basis=basis, low=low, high=high, variance_ratio=ratio)
    return (rgb * 255).round().byte().numpy(), params


def overview(images, local, shared, out, size):
    count = len(images)
    fig = Figure(figsize=(3.1 * count + 1, 10.2), facecolor="#f6f8fc")
    axes = fig.subplots(3, count, squeeze=False)
    fig.subplots_adjust(left=.8 / fig.get_figwidth(), right=.994, top=.90,
                        bottom=.018, wspace=.02, hspace=.02)
    fig.suptitle(f"DINOv3 SAT-493M   /   DIOR   /   {size // 16} x {size // 16} patches",
                 fontsize=14 if count > 1 else 9, y=.976)
    for col, (name, image) in enumerate(images.items()):
        axes[0, col].set_title(name, fontsize=12)
        for ax, data in zip(axes[:, col], (image, local[col], shared[col])):
            ax.imshow(data, interpolation="nearest" if isinstance(data, np.ndarray) else "antialiased")
            ax.set(xticks=[], yticks=[], frame_on=False)
    for ax, label in zip(axes[:, 0], ("Original", "Per-image PCA", "Shared PCA")):
        ax.set_ylabel(label, fontsize=12, labelpad=12)
    fig.savefig(out / "overview.png", dpi=180)
    fig.savefig(out / "preview.png", dpi=72)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA / "train/images")
    parser.add_argument("--ids", nargs="+", default=["10463", "09601", "14697", "07040", "01948"])
    parser.add_argument("--size", type=int, default=1600, help="Square input size divisible by 16")
    parser.add_argument("--out", type=Path, default=Path("runs/distillation/dior_pca"))
    parser.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.size < 32 or args.size % 16:
        parser.error("--size must be a multiple of 16 and at least 32")
    images = {}
    for name in args.ids:
        with Image.open(args.images / f"{name}.jpg") as image:
            images[name] = image.convert("RGB")

    args.out.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(SAT_TEACHER, local_files_only=True)
    teacher = Teacher(model).eval().to(args.device)
    side = args.size // 16
    features = []
    for name, image in images.items():
        inputs = teacher_input(to_tensor(image)[None].to(args.device), args.size)
        with torch.amp.autocast("cuda", enabled=args.device.type == "cuda"):
            # Teacher strips the CLS and register tokens before building the patch grid.
            patches = teacher(inputs)["patch"]
        features.append(patches[0].flatten(1).T.float().cpu())
        print(f"{name}: {tuple(features[-1].shape)}", flush=True)
    del teacher, model, patches, inputs

    shared, params = project_rgb(torch.cat(features))
    np.savez(args.out / "shared_basis.npz", **params)
    shared = shared.reshape(len(images), side, side, 3)
    local = []
    for index, (name, tokens) in enumerate(zip(images, features)):
        colors, params = project_rgb(tokens)
        local.append(colors.reshape(side, side, 3))
        np.savez(args.out / f"{name}_basis.npz", **params)
        for mode, rgb in (("local", local[-1]), ("shared", shared[index])):
            Image.fromarray(rgb).save(args.out / f"{name}_{mode}.png")
        print(f"{name}: first three components explain {params['variance_ratio'].sum():.1%}")
    overview(images, local, shared, args.out, args.size)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
