import argparse
import csv
from pathlib import Path

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm

from model import Detector
from decoder import decode_multiscale
from assign import assign
from loss import DetectionLoss
from dataloader import create_dataloader


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--nc", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")

    return parser.parse_args()


def run_epoch(model, loader, criterion, device, epoch,
              epochs, topk, scaler, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_box = 0.0
    total_cls = 0.0
    total_images = 0

    description = f"{epoch + 1}/{epochs}" if training else "Val"

    progress = tqdm(
        loader,
        desc=description,
        dynamic_ncols=True,
        leave=True
    )

    for images, gt_boxes, gt_classes in progress:

        images = images.to(device, non_blocking=True)

        gt_boxes = [
            box.to(device, non_blocking=True)
            for box in gt_boxes
        ]

        gt_classes = [
            cls.to(device, non_blocking=True)
            for cls in gt_classes
        ]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                enabled=scaler.is_enabled()
            ):
                preds = model(images)

            preds = tuple(p.float() for p in preds)

            bbox, cls_logits, grid = decode_multiscale(
                preds, model.head.strides
            )

            fg_mask, matched_gt = assign(
                bbox,
                cls_logits,
                grid,
                gt_boxes,
                gt_classes,
                topk=topk
            )

            loss, box_loss, cls_loss = criterion(
                bbox,
                cls_logits,
                gt_boxes,
                gt_classes,
                fg_mask,
                matched_gt
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch + 1}"
                )

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=10.0
                )

                scaler.step(optimizer)
                scaler.update()

        bs = images.shape[0]

        total_loss += loss.item() * bs
        total_box += box_loss.item() * bs
        total_cls += cls_loss.item() * bs
        total_images += bs

        memory = 0.0

        if device.type == "cuda":
            memory = torch.cuda.memory_reserved(device) / 1024**3

        progress.set_postfix({
            "GPU_mem": f"{memory:.2f}G",
            "box": f"{total_box / total_images:.4f}",
            "cls": f"{total_cls / total_images:.4f}",
            "loss": f"{total_loss / total_images:.4f}",
            "pos": int(fg_mask.sum().item()),
            "size": images.shape[-1]
        })

    return {
        "loss": total_loss / total_images,
        "box": total_box / total_images,
        "cls": total_cls / total_images
    }


def save_results(history, save_dir):

    epochs = range(1, len(history) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = [
        ("box", "Bounding Box Loss"),
        ("cls", "Classification Loss"),
        ("loss", "Total Loss")
    ]

    for ax, (key, title) in zip(axes, metrics):

        ax.plot(
            epochs,
            [h["train"][key] for h in history],
            label="Train"
        )

        ax.plot(
            epochs,
            [h["val"][key] for h in history],
            label="Validation"
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_dir / "results.png", dpi=150)
    plt.close(fig)

    with open(save_dir / "results.csv", "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_box",
            "train_cls",
            "train_loss",
            "val_box",
            "val_cls",
            "val_loss"
        ])

        for i, h in enumerate(history):

            writer.writerow([
                i + 1,
                h["train"]["box"],
                h["train"]["cls"],
                h["train"]["loss"],
                h["val"]["box"],
                h["val"]["cls"],
                h["val"]["loss"]
            ])


def train(args):

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    if args.imgsz % 32 != 0:
        raise ValueError("Image size must be divisible by 32")

    if args.resume:
        save_dir = Path(args.resume).parent.parent
    else:
        save_dir = Path("runs/train") / args.name

        if (save_dir / "weights" / "last.pt").exists():
            raise RuntimeError(
                "Experiment already exists. Use --resume or a new --name"
            )

    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_loader = create_dataloader(
        data=args.data,
        split="train",
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        workers=args.workers
    )

    val_loader = create_dataloader(
        data=args.data,
        split="val",
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        workers=args.workers
    )

    checkpoint = None
    args.use_fpn = True
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        args.use_fpn = checkpoint["args"].get("use_fpn", False)

    model = Detector(
        nc=args.nc,
        hidden=args.hidden,
        pretrained=not args.no_pretrained and not args.resume,
        use_fpn=args.use_fpn
    ).to(device)

    criterion = DetectionLoss().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp and device.type == "cuda"
    )

    start_epoch = 0
    best_loss = float("inf")
    history = []

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_loss"]
        history = checkpoint["history"]

        print(f"Resuming from epoch {start_epoch + 1}")

    params = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nDevice:           {device}")
    print(f"Parameters:       {params:,}")
    print(f"Trainable:        {trainable:,}")
    print(f"Training images:  {len(train_loader.dataset)}")
    print(f"Validation images:{len(val_loader.dataset)}")
    print(f"Image size:       {args.imgsz}")
    print(f"Batch size:       {args.batch_size}")
    print(f"Workers:          {args.workers}")
    print(f"AMP:              {scaler.is_enabled()}")
    print(f"Save directory:   {save_dir}")
    print(f"Epochs:           {args.epochs}\n")

    for epoch in range(start_epoch, args.epochs):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            epoch,
            args.epochs,
            args.topk,
            scaler,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            epoch,
            args.epochs,
            args.topk,
            scaler
        )

        history.append({
            "train": train_metrics,
            "val": val_metrics
        })

        is_best = val_metrics["loss"] < best_loss

        if is_best:
            best_loss = val_metrics["loss"]

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "history": history,
            "args": vars(args)
        }

        torch.save(checkpoint, weights_dir / "last.pt")

        if is_best:
            torch.save(checkpoint, weights_dir / "best.pt")

        save_results(history, save_dir)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train: {train_metrics['loss']:.4f} | "
            f"Val: {val_metrics['loss']:.4f} | "
            f"Best: {best_loss:.4f}"
            + (" | Best model saved" if is_best else "")
        )

    print(f"\nTraining completed. Results saved to {save_dir}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
