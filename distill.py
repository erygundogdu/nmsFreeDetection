import argparse
import csv
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from backbone import Backbone
import parallel_train as parallel
from dataloader import DIORDataset


SAT_TEACHER = "facebook/dinov3-vitl16-pretrain-sat493m"
DINO_STUDENT = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
DEFAULT_STAGE2_WEIGHT = 2.0
DEFAULT_STAGE4_WEIGHT = 0.5
DEFAULT_DATA = Path(__file__).resolve().parent.parent / "yolov7-improved-ws/data/YOLODIOR-R"
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


# ============================================================
# Normalization
# ============================================================

def normalize_image(x, mean, std):

    mean = x.new_tensor(mean).view(1, 3, 1, 1)
    std = x.new_tensor(std).view(1, 3, 1, 1)

    return (x - mean) / std


# ============================================================
# Memory-efficient exact Gram loss
# ============================================================

def resize_map(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)


def teacher_input(images, size):
    resized = resize_map(images, (size, size)).clamp(0, 1)
    return normalize_image(resized, SAT_MEAN, SAT_STD)


def patch_vectors(features, size):
    features = resize_map(features.float(), size)
    return F.normalize(features.flatten(2), dim=1)


def gram_loss(student, teacher):
    with torch.amp.autocast("cuda", enabled=False):
        vectors = F.normalize(teacher.float().flatten(2), dim=1)
        return _stage_gram_loss(student, teacher.shape[-2:], vectors, _gram_energy(vectors))


def _gram_energy(vectors):
    return (vectors @ vectors.transpose(1, 2)).square().sum()


def _stage_gram_loss(student, size, t, teacher_energy):
    # Align student features to the selected comparison grid before normalization.
    student = student.float()
    if student.shape[-2:] != size:
        student = F.interpolate(
            student, size=size, mode="bilinear", align_corners=False
        )
    s = F.normalize(student.flatten(2), dim=1)
    cross = s @ t.transpose(1, 2)
    # Exact MSE(S^T S, T^T T) without constructing token-by-token matrices.
    loss = _gram_energy(s) + teacher_energy - 2.0 * cross.square().sum()
    batch, _, tokens = s.shape
    return (loss / (batch * tokens**2)).clamp_min(0.0)



# ============================================================
# Global distillation head
# ============================================================

class GlobalHead(nn.Module):

    def __init__(self, in_dim=768, out_dim=1024):

        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, out_dim),
        )

    def forward(self, x):

        # Global average pooling
        x = x.mean(dim=(2, 3))

        return self.mlp(x)


# ============================================================
# Student
# ============================================================

class Student(nn.Module):

    def __init__(self, backbone):

        super().__init__()

        self.backbone = backbone
        self.global_head = GlobalHead(768, 1024)

    def forward(self, x):

        if isinstance(self.backbone, Backbone):
            stage2, stage3, stage4 = self.backbone(x)
        else:
            # Original DINOv3 ConvNeXt Torch Hub student.
            features = []
            for downsample, stage in zip(self.backbone.downsample_layers, self.backbone.stages):
                x = stage(downsample(x))
                features.append(x)
            stage2, stage3, stage4 = features[1:]

        return {
            "stage2": stage2,
            "stage3": stage3,
            "stage4": stage4,
            "global": self.global_head(stage4),
        }


# ============================================================
# Teacher
# ============================================================

class Teacher(nn.Module):

    def __init__(self, backbone):

        super().__init__()

        self.backbone = backbone

        self.backbone.requires_grad_(False)
        self.backbone.eval()

    @torch.no_grad()
    def forward(self, x):

        B, _, H, W = x.shape

        if hasattr(self.backbone, "forward_features"):
            outputs = self.backbone.forward_features(x)
            cls_token = outputs["x_norm_clstoken"]
            patch_tokens = outputs["x_norm_patchtokens"]
        else:
            tokens = self.backbone(pixel_values=x).last_hidden_state
            cls_token = tokens[:, 0]
            patch_tokens = tokens[:, 1 + self.backbone.config.num_register_tokens:]

        # B, N, D -> B, D, H/16, W/16
        patch_map = patch_tokens.transpose(1, 2).reshape(
            B,
            patch_tokens.shape[-1],
            H // 16,
            W // 16,
        )

        return {
            "global": cls_token,
            "patch": patch_map,
        }


# ============================================================
# Combined distillation loss
# ============================================================

class DistillationLoss(nn.Module):

    def __init__(
        self,
        lambda_global=1.0,
        lambda_stage2=DEFAULT_STAGE2_WEIGHT,
        lambda_stage3=1.0,
        lambda_stage4=DEFAULT_STAGE4_WEIGHT,
    ):

        super().__init__()

        self.lambda_global = lambda_global
        self.lambda_stage2 = lambda_stage2
        self.lambda_stage3 = lambda_stage3
        self.lambda_stage4 = lambda_stage4

    def forward(self, student, teacher):

        with torch.amp.autocast("cuda", enabled=False):

            loss_global = (
                1.0 - F.cosine_similarity(
                    student["global"].float(),
                    teacher["global"].float(),
                    dim=-1,
                )
            ).mean()

            patch = teacher["patch"]
            loss_stage2 = gram_loss(student["stage2"], patch)

            # Share the bicubic teacher target at Stage 3 resolution.
            # Only Stage 4 needs bilinear upsampling to match this grid.
            size = student["stage3"].shape[-2:]
            vectors = patch_vectors(patch, size)
            energy = _gram_energy(vectors)
            loss_stage3 = _stage_gram_loss(student["stage3"], size, vectors, energy)
            loss_stage4 = _stage_gram_loss(student["stage4"], size, vectors, energy)

        loss = (
            self.lambda_global * loss_global
            + self.lambda_stage2 * loss_stage2
            + self.lambda_stage3 * loss_stage3
            + self.lambda_stage4 * loss_stage4
        )

        return loss, {
            "global": loss_global.detach().item(),
            "gram2": loss_stage2.detach().item(),
            "gram3": loss_stage3.detach().item(),
            "gram4": loss_stage4.detach().item(),
            "total": loss.detach().item(),
        }


# ============================================================
# Model loading
# ============================================================

def load_dino_model(model_id, directory=None):
    """Prefer portable files, then the local Hugging Face cache, then the Hub."""
    from transformers import AutoModel
    if directory is not None and directory.exists():
        for name in ('config.json', 'model.safetensors'):
            if not (directory / name).is_file():
                raise FileNotFoundError(f'Incomplete model directory: missing {directory / name}')
        return AutoModel.from_pretrained(str(directory), local_files_only=True)
    try:
        return AutoModel.from_pretrained(model_id, local_files_only=True)
    except OSError:
        parallel.log(f'Downloading {model_id} from Hugging Face')
    try:
        return AutoModel.from_pretrained(model_id)
    except OSError as exc:
        raise RuntimeError(f'Could not load {model_id}. Copy the weights folder or sign in '
                           'with hf auth login using an account with model access.') from exc


@torch.no_grad()
def load_dino_student(directory=None):
    """Copy DINOv3's four ConvNeXt stages into the detector's checkpoint layout."""
    source = load_dino_model(DINO_STUDENT, directory)
    backbone = Backbone(pretrained=False)
    stages = (backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4)
    for src, dst in zip(source.model.stages, stages, strict=True):
        dst[0].load_state_dict(src.downsample_layers.state_dict())
        for layer, block in zip(src.layers, dst[1], strict=True):
            # torchvision interleaves permutations and GELU with the learned layers.
            block.block[0].load_state_dict(layer.depthwise_conv.state_dict())
            block.block[2].load_state_dict(layer.layer_norm.state_dict())
            block.block[3].load_state_dict(layer.pointwise_conv1.state_dict())
            block.block[5].load_state_dict(layer.pointwise_conv2.state_dict())
            block.layer_scale.copy_(layer.gamma[:, None, None])
            block.stochastic_depth.p = source.config.drop_path_rate
    return backbone


def load_models(args, device):

    if (args.teacher_weights or args.student_weights) and not args.repo:
        raise ValueError("Local Torch Hub weights require --repo.")

    if args.teacher_weights:
        teacher_backbone = torch.hub.load(
            args.repo, "dinov3_vitl16", source="local",
            weights=str(Path(args.teacher_weights).resolve()),
        )
    else:
        teacher_backbone = load_dino_model(SAT_TEACHER)

    if args.student_weights:
        student_backbone = torch.hub.load(
            args.repo, "dinov3_convnext_tiny", source="local",
            weights=str(Path(args.student_weights).resolve()),
        )
    else:
        student_backbone = load_dino_student()

    parallel.log(f"Student ConvNeXt-Tiny initialized from {args.student_weights or DINO_STUDENT}")
    teacher = Teacher(teacher_backbone).to(device)
    student = Student(student_backbone).to(device)

    teacher.eval()

    return teacher, student


# ============================================================
# Training
# ============================================================

def export_epoch_maps(args, epoch, teacher, student):
    if args.feature_every <= 0 or epoch % args.feature_every:
        return
    try:
        from feature_maps import save_maps
        save_maps(args, epoch, teacher, student, teacher_input)
    except Exception as exc:
        parallel.log(f"Feature export failed at epoch {epoch}: {exc!r}", flush=True)


def train(args):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    if args.imgsz % 32 != 0:
        raise ValueError("Student image size must be divisible by 32.")

    if args.teacher_imgsz % 16 != 0:
        raise ValueError("Teacher image size must be divisible by 16.")

    if min(args.accumulate, args.batch_size, args.log_every) < 1:
        raise ValueError("Batch size, accumulation and logging interval must be positive.")

    device = torch.device(args.device)

    world = parallel.world_size()
    local_batch = args.batch_size * parallel.local_replicas()
    rank = parallel.rank()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    torch.backends.cudnn.benchmark = True

    # Preserve FP32 precision for Gram matrix products
    torch.backends.cuda.matmul.allow_tf32 = False

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Dataset
    dataset = DIORDataset(args.data, args.imgsz)

    sampler = parallel.sampler(dataset, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_size=local_batch,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        multiprocessing_context=parallel.loader_context(args.workers),
        pin_memory=True,
        drop_last=False,
    )

    # Models
    teacher, student = load_models(args, device)
    # Local Hub backbones can include an unused classification head.
    distributed_student = parallel.wrap(student, find_unused_parameters=bool(args.student_weights))
    train_teacher = parallel.wrap(teacher) if parallel.local_replicas() > 1 else teacher
    if rank == 0:
        export_epoch_maps(args, 0, teacher, student)
    parallel.barrier()

    # Optimizer
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    criterion = DistillationLoss(
        lambda_global=args.lambda_global,
        lambda_stage2=args.lambda_stage2,
        lambda_stage3=args.lambda_stage3,
        lambda_stage4=args.lambda_stage4,
    )

    # YOLOv7-style automatic mixed precision
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)

    effective = local_batch * args.accumulate
    log_path = save_dir / "metrics.csv"
    grid = args.teacher_imgsz // 16
    shared_grid = args.imgsz // 16
    parallel.log(f"Hybrid Gram grids  G2 {grid}x{grid}  |  G3/G4 {shared_grid}x{shared_grid}")
    parallel.log(f"Loss weights  global={args.lambda_global:g}  G2={args.lambda_stage2:g}  "
          f"G3={args.lambda_stage3:g}  G4={args.lambda_stage4:g}")
    parallel.log(f"AdamW  betas={optimizer.defaults['betas']}  lr={args.lr:g}  wd={args.weight_decay:g}")
    parallel.log(f"Batch {parallel.gpu_count()} GPUs x {args.batch_size} x {args.accumulate} passes = {effective * world} images/update"
          f"  |  Student {args.imgsz}  Teacher {args.teacher_imgsz}  |  {log_path}")

    # DINOv3 ConvNeXt LVD normalization
    student_mean = (0.485, 0.456, 0.406)
    student_std = (0.229, 0.224, 0.225)

    best_loss = float("inf")

    for epoch in range(args.epochs):

        if sampler is not None:
            sampler.set_epoch(epoch)
        student.train()
        teacher.eval()

        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        totals = dict.fromkeys(("total", "global", "gram2", "gram3", "gram4"), 0.0)
        seen = updates = skipped = 0
        lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        parallel.log(f"\nEpoch {epoch+1}/{args.epochs}   LR {lr:.3g}   Running averages")
        parallel.log("  Images  Updates     Loss   Global       G2       G3       G4   img/s  Peak GB  AMP skips")
        pbar = tqdm(loader, disable=rank != 0, dynamic_ncols=True, unit="batch", mininterval=0.5, leave=False)
        for step, images in enumerate(pbar, 1):

            images = images.to(
                device,
                non_blocking=True,
            )

            # Weight each image equally, including a partial final accumulation window.
            if (step - 1) % args.accumulate == 0:
                window_size = min(effective, len(loader.sampler) - seen)
            teacher_images = teacher_input(images, args.teacher_imgsz)

            student_images = normalize_image(
                images,
                student_mean,
                student_std,
            )

            do_update = step % args.accumulate == 0 or step == len(loader)
            with parallel.accumulate(distributed_student, do_update):
                # FP16 AMP
                with torch.amp.autocast(
                    "cuda",
                    enabled=True,
                    dtype=torch.float16,
                ):

                    with torch.no_grad():
                        teacher_outputs = train_teacher(teacher_images)

                    student_outputs = distributed_student(student_images)

                    loss, metrics = criterion(
                        student_outputs,
                        teacher_outputs,
                    )

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss detected: {metrics}"
                    )

                n = images.shape[0]
                scaler.scale(loss * (n / window_size)).backward()
            seen += n
            for key in totals:
                totals[key] += metrics[key] * n

            if do_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=10.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    skipped += 1
                else:
                    updates += 1
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix_str(
                f"loss {totals['total']/seen:.4f}  updates {updates}", refresh=False
            )
            if step % args.log_every == 0 or step == len(loader):
                avg = parallel.mean_metrics({k: v / seen for k, v in totals.items()}, device)
                if rank != 0:
                    continue
                speed = seen * world / (time.monotonic() - start)
                peak = torch.cuda.max_memory_allocated(device) / 1024**3
                losses = " ".join(f"{value:8.4f}" for value in avg.values())
                tqdm.write(f"{seen * world:8} {updates:8} {losses} {speed:7.2f} {peak:8.2f} {skipped:10}")
                row = dict(epoch=epoch+1, images=seen * world, updates=updates, lr=lr, **avg,
                           images_per_sec=speed, peak_gib=peak, amp_skips=skipped)
                with log_path.open("a", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=row)
                    if file.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)

        if not updates:
            raise FloatingPointError("AMP skipped every update. Check gradients and loss scaling.")
        scheduler.step()
        if rank != 0:
            parallel.barrier()
            continue
        epoch_loss = avg["total"]
        parallel.log(f"Epoch {epoch+1} complete  |  loss {epoch_loss:.6f}  |  "
              f"best {min(best_loss, epoch_loss):.6f}  |  {time.monotonic()-start:.1f}s")

        # Save full training checkpoint
        checkpoint = {
            "epoch": epoch + 1,
            "backbone": student.backbone.state_dict(),
            "global_head": student.global_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "loss": epoch_loss,
            "args": vars(args),
        }

        torch.save(
            checkpoint,
            save_dir / "last.pt",
        )

        if epoch_loss < best_loss:

            best_loss = epoch_loss

            torch.save(
                checkpoint,
                save_dir / "best.pt",
            )

            # Backbone only, without distillation head
            torch.save(
                student.backbone.state_dict(),
                save_dir / "backbone_best.pth",
            )

            parallel.log("Best backbone saved.")

        export_epoch_maps(args, epoch + 1, teacher, student)
        parallel.barrier()


# ============================================================
# Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--repo")
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help="Dataset root (excluding go_pro_tayfun) or a single images directory")

    parser.add_argument("--teacher-weights")
    parser.add_argument("--student-weights")

    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--teacher-imgsz", type=int, default=1600)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--feature-every", type=int, default=5,
                        help="Save feature maps at epoch 0 and every N epochs (0 disables)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=8, help="Batches per AdamW update")
    parser.add_argument("--log-every", type=int, default=100, help="Batches per console and CSV row")
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--lambda-global", type=float, default=1.0)
    parser.add_argument("--lambda-stage2", type=float, default=DEFAULT_STAGE2_WEIGHT)
    parser.add_argument("--lambda-stage3", type=float, default=1.0)
    parser.add_argument("--lambda-stage4", type=float, default=DEFAULT_STAGE4_WEIGHT)

    parallel.add_device_argument(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", default="runs/distillation")

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()
    parallel.launch(train, args)
