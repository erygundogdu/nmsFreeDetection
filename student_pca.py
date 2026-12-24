"""Export per-scene and shared DIOR PCA maps for a distilled ConvNeXt-Tiny."""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

from backbone import Backbone
from dataloader import letterbox
from dior_pca import DEFAULT_DATA, project_rgb
from distill import load_dino_student


def render(images, levels, mode, folder, epoch, size):
    fig = Figure(figsize=(3.1 * len(images) + 1, 16.6), facecolor="#f6f8fc")
    axes = fig.subplots(5, len(images), squeeze=False)
    fig.subplots_adjust(left=.8 / fig.get_figwidth(), right=.994, top=.935,
                        bottom=.016, wspace=.02, hspace=.02)
    title = "Per-image PCA" if mode == "local" else "Shared PCA per stage"
    fig.suptitle(f"ConvNeXt-Tiny   /   Epoch {epoch}   /   {title}",
                 fontsize=15 if len(images) > 1 else 9, y=.98)
    axes[0, 0].set_ylabel(f"DIOR   /   {size} px")
    for col, (name, image) in enumerate(images.items()):
        axes[0, col].set_title(name)
        axes[0, col].imshow(image)
    for row, (stage, maps) in enumerate(levels.items(), 1):
        side = maps[mode][0].shape[0]
        axes[row, 0].set_ylabel(f"{stage}   /   {side} x {side}", fontsize=12)
        for ax, rgb in zip(axes[row], maps[mode]):
            ax.imshow(rgb, interpolation="nearest")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[], frame_on=False)
    fig.savefig(folder / f"{mode}.png", dpi=160)
    fig.savefig(folder / f"{mode}_preview.png", dpi=62)


def export_level(features, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    side = features[0].shape[-1]
    tokens = [f.flatten(1).T for f in features]
    shared, params = project_rgb(torch.cat(tokens))
    np.savez(folder / "shared_basis.npz", **params)
    maps = {"shared": shared.reshape(len(tokens), side, side, 3), "local": []}
    for i, (name, x) in enumerate(zip(names, tokens)):
        rgb, params = project_rgb(x)
        np.savez(folder / f"{name}_basis.npz", **params)
        maps["local"].append(rgb.reshape(side, side, 3))
        for mode, colors in maps.items():
            Image.fromarray(colors[i]).save(folder / f"{name}_{mode}.png")
    return maps


def extract(student, images, device):
    student.eval().to(device)
    features = {key: [] for key in ("P2", "P3", "P4", "P5")}
    for image in images.values():
        x = normalize(to_tensor(image), (.485, .456, .406), (.229, .224, .225))
        x = x[None].to(device)
        for i, stage in enumerate(features, 1):
            x = getattr(student, f"stage{i}")(x)
            features[stage].append(x[0].cpu())
    return features


def compare(initial, trained, images, epoch, folder):
    fig = Figure(figsize=(3.1 * len(images) + 1, 26), facecolor="#f6f8fc")
    axes = fig.subplots(8, len(images), squeeze=False)
    fig.subplots_adjust(left=.85 / fig.get_figwidth(), right=.995, top=.956,
                        bottom=.012, wspace=.02, hspace=.03)
    fig.suptitle("Shared PCA per stage across both checkpoints", y=.99)
    for col, name in enumerate(images):
        axes[0, col].set_title(name)
    for i, stage in enumerate(initial):
        tensors = initial[stage] + trained[stage]
        side = tensors[0].shape[-1]
        colors, params = project_rgb(torch.cat([t.flatten(1).T for t in tensors]))
        np.savez(folder / f"{stage}_joint_basis.npz", **params)
        for j, maps in enumerate(colors.reshape(2, len(images), side, side, 3)):
            row = axes[2*i+j]
            row[0].set_ylabel(f"{stage}   /   Epoch {epoch if j else 0}", fontsize=12)
            for ax, rgb in zip(row, maps):
                ax.imshow(rgb, interpolation="nearest")
                ax.set(xticks=[], yticks=[], frame_on=False)
    fig.savefig(folder / "vs_initial.png", dpi=150)
    fig.savefig(folder / "vs_initial_preview.png", dpi=55)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, default=Path("runs/distillation/best.pt"))
    source.add_argument("--initial", action="store_true", help="Use pretrained DINOv3 ConvNeXt-Tiny only")
    parser.add_argument("--compare-initial", action="store_true", help="Also project both models onto the same PCA axes")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA / "train/images")
    parser.add_argument("--ids", nargs="+", default=["10463", "09601", "14697", "07040", "01948"])
    parser.add_argument("--out", type=Path, default=Path("runs/distillation/student_pca"))
    parser.add_argument("--device", type=torch.device, default="cpu")
    args = parser.parse_args()
    if args.initial and args.compare_initial:
        parser.error("Use --compare-initial with a trained checkpoint")
    if args.initial:
        epoch, size = 0, 800
        student = load_dino_student()
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        epoch, size = checkpoint["epoch"], checkpoint["args"]["imgsz"]
        print(f"{args.checkpoint}  epoch {epoch}  loss {checkpoint['loss']:.6f}  input {size}")
        student = Backbone(pretrained=False)
        student.load_state_dict(checkpoint["backbone"])
        del checkpoint
    folder = args.out / f"epoch_{epoch:03d}"
    images = {}
    for name in dict.fromkeys(args.ids):
        with Image.open(args.images / f"{name}.jpg") as src:
            images[name], _ = letterbox(src.convert("RGB"), None, size)
    features = extract(student, images, args.device)
    levels = {k: export_level(v, images, folder / k) for k, v in features.items()}
    for mode in ("local", "shared"):
        render(images, levels, mode, folder, epoch, size)
    if args.compare_initial:
        initial = extract(load_dino_student(), images, args.device)
        compare(initial, features, images, epoch, folder)
    print(folder.resolve())


if __name__ == "__main__":
    main()
