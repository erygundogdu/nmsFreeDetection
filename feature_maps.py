"""Fixed, unaugmented feature probes for satellite distillation."""
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor, normalize

from dataloader import letterbox

DIOR = {"10463": (320, 248), "09601": (194, 181), "14697": (430, 558),
        "07040": (274, 376), "01948": (302, 450)}
BARTIN = ("1100_260", "out_28620", "sabah2_14", "oglen1_360", "aksam1_232")


def probes(data):
    root = Path(data)
    images = root / "train/images" if (root / "train/images").is_dir() else root
    for name, (x, y) in DIOR.items():
        path = images / f"{name}.jpg"
        if path.is_file():
            yield "dior", path, (x / 800, y / 800)
    bartin = images.parent.parent.parent / "BARTIN_GEMI_SPLIT/val"
    for name in BARTIN:
        path = bartin / "images" / f"{name}_crop1664.jpg"
        label = bartin / "labels" / path.with_suffix(".txt").name
        if path.is_file() and label.is_file():
            fields = label.read_text().split()
            if len(fields) >= 5:
                yield "bartin", path, (float(fields[1]), float(fields[2]))


def cosine_map(features, xy):
    _, _, h, w = features.shape
    x, y = min(int(xy[0]*w), w-1), min(int(xy[1]*h), h-1)
    v = F.normalize(features[0].float(), dim=0)
    return (v[:, y, x] @ v.flatten(1)).reshape(h, w).cpu()


def render(samples, dest, epoch, zoom=False):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3 * len(samples) + 0.8, 16))
    axes = fig.subplots(5, len(samples), squeeze=False)
    fig.subplots_adjust(left=.055, right=.996, top=.94, bottom=.04, hspace=.012, wspace=.012)
    for col, (name, image, xy, maps) in enumerate(samples):
        x, y = xy
        side = .24 if zoom else 1.
        left, top = [min(max(p-side/2, 0), 1-side) for p in xy]
        axes[0, col].set_title(name.replace("_crop1664", ""), fontsize=12)
        for row, ax in enumerate(axes[:, col]):
            if row == 0:
                ax.imshow(image, extent=(0, 1, 1, 0))
            else:
                heat = ax.imshow(maps[row-1].numpy(), extent=(0, 1, 1, 0),
                                 cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax.scatter(x, y, s=12, color="red", edgecolors="white", linewidths=.5)
            ax.set(xlim=(left, left+side), ylim=(top+side, top), xticks=[], yticks=[])
            ax.set_frame_on(False)
    axes[0, 0].set_ylabel("Input")
    for ax, label, m in zip(axes[1:, 0], ("Teacher", "P3", "P4", "P5"), samples[0][3]):
        ax.set_ylabel(f"{label}   {m.shape[0]} x {m.shape[1]}")
    fig.suptitle(f"{dest.stem.upper()}    /    Epoch {epoch}    /    Patch cosine similarity", y=.982)
    fig.colorbar(heat, cax=fig.add_axes([.35, .021, .34, .01]), orientation="horizontal")
    fig.savefig(dest, dpi=130)
    fig.clear()


def compare_dior(image, folder, epoch):
    """Compare a fixed vehicle anchor with the pretrained student's native grids."""
    from matplotlib.figure import Figure

    filename = "dior_10463.pt"
    baseline = folder.parent / "epoch_000" / filename
    if not baseline.exists():
        return
    before, after = [torch.load(p, map_location="cpu", weights_only=True)
                     for p in (baseline, folder / filename)]
    xy = after["xy"]
    teacher = after["teacher_cosine"]
    if before["xy"] != xy or before["teacher_cosine"].shape != teacher.shape:
        return
    fig = Figure(figsize=(14, 8))
    axes = fig.subplots(2, 4)
    fig.subplots_adjust(left=.055, right=.99, top=.87, bottom=.11, wspace=.04, hspace=.23)
    fig.suptitle("DIOR 10463    /    Araç merkezine göre kosinüs benzerliği", fontsize=17)
    for row, (state, label) in enumerate(((before, "Epoch 0"), (after, f"Epoch {epoch}"))):
        axes[row, 0].set_title("Referans görüntü" if not row else "DINOv3 SAT-493M")
        for col, ax in enumerate(axes[row]):
            if col == 0 and row == 0:
                ax.imshow(image, extent=(0, 1, 1, 0))
            else:
                m = teacher
                if col:
                    key = f"P{col+2}"
                    m = cosine_map(state[key][None], xy)
                    # Compare displayed maps on the teacher grid without smoothing.
                    aligned = F.interpolate(m[None, None], size=teacher.shape, mode="nearest")[0, 0]
                    mae = (aligned - teacher).abs().mean().item()
                    ax.set_title(f"{key}   {m.shape[0]}×{m.shape[1]}    MAE {mae:.3f}")
                heat = ax.imshow(m.numpy(), extent=(0, 1, 1, 0), cmap="viridis",
                                 vmin=0, vmax=1, interpolation="nearest")
            ax.scatter(*xy, s=18, color="red", edgecolors="white", linewidths=.6)
            ax.set(xlim=(0, 1), ylim=(1, 0), xticks=[], yticks=[])
            ax.set_frame_on(False)
        axes[row, 1].set_xlabel(label, fontsize=12)
        for ax in axes[row, 2:]:
            ax.set_xlabel(label, fontsize=12)
    fig.colorbar(heat, cax=fig.add_axes([.2, .053, .6, .016]), orientation="horizontal")
    fig.savefig(folder / "dior_10463_comparison.png", dpi=160)
    fig.clear()


@torch.inference_mode()
def save_maps(args, epoch, teacher, student, teacher_input):
    folder = Path(args.save_dir) / "feature_maps" / f"epoch_{epoch:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    device = next(student.parameters()).device
    groups = {}
    training = student.training
    student.eval()
    try:
        for group, path, xy in probes(args.data):
            with Image.open(path) as src:
                image, _ = letterbox(src.convert("RGB"), None, args.imgsz)
            inputs = to_tensor(image).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                ref = teacher(teacher_input(inputs, args.teacher_imgsz))["patch"]
                output = student(normalize(inputs, (.485, .456, .406), (.229, .224, .225)))
            # Keep native maps, especially P5 before training-time interpolation.
            stages = {f"P{i+1}": output[f"stage{i}"] for i in (2, 3, 4)}
            maps = [cosine_map(f, xy) for f in (ref, *stages.values())]
            torch.save({"xy": xy, "teacher_cosine": maps[0],
                        **{k: v[0].cpu() for k, v in stages.items()}},
                       folder / f"{group}_{path.stem}.pt")
            groups.setdefault(group, []).append((path.stem, image, xy, maps))
        if not groups:
            print(f"No fixed probe images found under {args.data}")
        for group, samples in groups.items():
            render(samples, folder / f"{group}.png", epoch)
            if group == "bartin":
                render(samples, folder / "bartin_zoom.png", epoch, zoom=True)
            if group == "dior" and epoch:
                for name, image, _, _ in samples:
                    if name == "10463":
                        compare_dior(image, folder, epoch)
        print(f"Saved feature maps in {folder}", flush=True)
    finally:
        student.train(training)


if __name__ == "__main__":
    # Standalone export for runs started before the training hook was installed.
    import argparse
    from distill import load_models, teacher_input, DEFAULT_DATA
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-dir", default="runs/distillation")
    opts = parser.parse_args()
    checkpoint = torch.load(opts.checkpoint, map_location="cpu", weights_only=True) if opts.checkpoint else None
    args = argparse.Namespace(**checkpoint["args"]) if checkpoint else argparse.Namespace(
        repo=None, teacher_weights=None, student_weights=None, data=str(DEFAULT_DATA),
        imgsz=800, teacher_imgsz=1600)
    args.save_dir = opts.save_dir
    teacher, student = load_models(args, torch.device("cuda"))
    if checkpoint:
        student.backbone.load_state_dict(checkpoint["backbone"])
        student.global_head.load_state_dict(checkpoint["global_head"])
    save_maps(args, checkpoint["epoch"] if checkpoint else 0, teacher, student, teacher_input)
