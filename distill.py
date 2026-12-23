import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm


# ============================================================
# Dataset
# ============================================================

class DIORDataset(Dataset):

    def __init__(self, root, imgsz=800):

        extensions = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}

        self.files = sorted([
            p for p in Path(root).rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        ])

        if not self.files:
            raise RuntimeError(f"No images found in {root}")

        self.transform = transforms.Compose([
            transforms.Resize(
                (imgsz, imgsz),
                interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
        ])

        print(f"Dataset: {len(self.files)} images")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        with Image.open(self.files[index]) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image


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

def gram_loss(student, teacher):

    with torch.cuda.amp.autocast(enabled=False):

        student = student.float()
        teacher = teacher.float()

        if teacher.shape[-2:] != student.shape[-2:]:

            teacher = F.interpolate(
                teacher,
                size=student.shape[-2:],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

        # B, C, H, W -> B, C, N
        s = student.flatten(2)
        t = teacher.flatten(2)

        # Channel-wise L2 normalization
        s = F.normalize(s, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)

        # Exact equivalent of:
        # MSE(S^T @ S, T^T @ T)
        ss = s @ s.transpose(1, 2)
        tt = t @ t.transpose(1, 2)
        st = s @ t.transpose(1, 2)

        loss = (
            ss.square().sum()
            + tt.square().sum()
            - 2.0 * st.square().sum()
        )

        B, _, N = s.shape

        loss = loss / (B * N * N)

        return loss.clamp_min(0.0)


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

        features = []

        for i in range(4):

            x = self.backbone.downsample_layers[i](x)
            x = self.backbone.stages[i](x)

            features.append(x)

        global_feature = self.global_head(features[-1])

        return {
            "stage2": features[1],
            "stage3": features[2],
            "stage4": features[3],
            "global": global_feature,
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

        outputs = self.backbone.forward_features(x)

        cls_token = outputs["x_norm_clstoken"]
        patch_tokens = outputs["x_norm_patchtokens"]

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
        lambda_stage2=1.0,
        lambda_stage3=1.0,
        lambda_stage4=1.0,
    ):

        super().__init__()

        self.lambda_global = lambda_global
        self.lambda_stage2 = lambda_stage2
        self.lambda_stage3 = lambda_stage3
        self.lambda_stage4 = lambda_stage4

    def forward(self, student, teacher):

        with torch.cuda.amp.autocast(enabled=False):

            loss_global = (
                1.0 - F.cosine_similarity(
                    student["global"].float(),
                    teacher["global"].float(),
                    dim=-1,
                )
            ).mean()

        loss_stage2 = gram_loss(
            student["stage2"],
            teacher["patch"],
        )

        loss_stage3 = gram_loss(
            student["stage3"],
            teacher["patch"],
        )

        loss_stage4 = gram_loss(
            student["stage4"],
            teacher["patch"],
        )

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

def load_models(args, device):

    repo = str(Path(args.repo).resolve())

    teacher_backbone = torch.hub.load(
        repo,
        "dinov3_vitl16",
        source="local",
        weights=str(Path(args.teacher_weights).resolve()),
    )

    student_backbone = torch.hub.load(
        repo,
        "dinov3_convnext_tiny",
        source="local",
        weights=str(Path(args.student_weights).resolve()),
    )

    teacher = Teacher(teacher_backbone).to(device)
    student = Student(student_backbone).to(device)

    teacher.eval()

    return teacher, student


# ============================================================
# Training
# ============================================================

def train(args):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    if args.imgsz % 32 != 0:
        raise ValueError("Student image size must be divisible by 32.")

    if args.teacher_imgsz % 16 != 0:
        raise ValueError("Teacher image size must be divisible by 16.")

    device = torch.device(args.device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True

    # Preserve FP32 precision for Gram matrix products
    torch.backends.cuda.matmul.allow_tf32 = False

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Dataset
    dataset = DIORDataset(args.data, args.imgsz)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    # Models
    teacher, student = load_models(args, device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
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
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    # DINOv3 SAT normalization
    teacher_mean = (0.430, 0.411, 0.296)
    teacher_std = (0.213, 0.156, 0.143)

    # DINOv3 ConvNeXt LVD normalization
    student_mean = (0.485, 0.456, 0.406)
    student_std = (0.229, 0.224, 0.225)

    best_loss = float("inf")

    for epoch in range(args.epochs):

        student.train()
        teacher.eval()

        epoch_loss = 0.0

        pbar = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )

        for images in pbar:

            images = images.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(set_to_none=True)

            # Same image and spatial augmentation for both models
            teacher_images = F.interpolate(
                images,
                size=(
                    args.teacher_imgsz,
                    args.teacher_imgsz,
                ),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0.0, 1.0)

            teacher_images = normalize_image(
                teacher_images,
                teacher_mean,
                teacher_std,
            )

            student_images = normalize_image(
                images,
                student_mean,
                student_std,
            )

            # FP16 AMP
            with torch.cuda.amp.autocast(
                enabled=True,
                dtype=torch.float16,
            ):

                with torch.no_grad():
                    teacher_outputs = teacher(teacher_images)

                student_outputs = student(student_images)

                loss, metrics = criterion(
                    student_outputs,
                    teacher_outputs,
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss detected: {metrics}"
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                student.parameters(),
                max_norm=10.0,
            )

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += metrics["total"]

            pbar.set_postfix({
                "global": f'{metrics["global"]:.4f}',
                "G2": f'{metrics["gram2"]:.4f}',
                "G3": f'{metrics["gram3"]:.4f}',
                "G4": f'{metrics["gram4"]:.4f}',
                "loss": f'{metrics["total"]:.4f}',
                "VRAM": (
                    f"{torch.cuda.max_memory_allocated(device)"
                    f" / 1024**3:.2f}G"
                ),
            })

        epoch_loss /= len(loader)

        scheduler.step()

        print(
            f"Epoch: {epoch + 1} | "
            f"Loss: {epoch_loss:.6f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.8f}"
        )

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

            print("Best backbone saved.")


# ============================================================
# Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--repo", required=True)
    parser.add_argument("--data", required=True)

    parser.add_argument("--teacher-weights", required=True)
    parser.add_argument("--student-weights", required=True)

    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--teacher-imgsz", type=int, default=1600)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--lambda-global", type=float, default=1.0)
    parser.add_argument("--lambda-stage2", type=float, default=1.0)
    parser.add_argument("--lambda-stage3", type=float, default=1.0)
    parser.add_argument("--lambda-stage4", type=float, default=1.0)

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", default="runs/distillation")

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()
    train(args)