import torch
import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
import yaml


def load_data_config(data):
    yaml_path = Path(data).resolve()

    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    root = Path(config.get("path", yaml_path.parent))

    if not root.is_absolute():
        root = yaml_path.parent / root

    config["train"] = root / config["train"]
    config["val"] = root / config["val"]

    return config

class Augmentation:
    def __init__(self, hflip=0.5, vflip=0.5):
        self.hflip = hflip
        self.vflip = vflip

    def __call__(self, image, boxes, classes):
        W, H = image.size

        if random.random() < self.hflip:
            image = TF.hflip(image)
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]

        if random.random() < self.vflip:
            image = TF.vflip(image)
            boxes[:, [1, 3]] = H - boxes[:, [3, 1]]

        return image, boxes, classes


def letterbox(image, boxes, imgsz):
    W, H = image.size

    scale = min(imgsz / W, imgsz / H)

    nw = max(1, round(W * scale))
    nh = max(1, round(H * scale))

    image = image.resize((nw, nh), Image.Resampling.BILINEAR)

    px = (imgsz - nw) // 2
    py = (imgsz - nh) // 2

    canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    canvas.paste(image, (px, py))

    boxes[:, [0, 2]] = boxes[:, [0, 2]] * (nw / W) + px
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * (nh / H) + py

    return canvas, boxes


class YOLODataset(Dataset):
    def __init__(self, img_dir, imgsz=640, augmentation=None):

        self.imgsz = imgsz
        self.augmentation = augmentation
        self.img_dir = Path(img_dir)

        parts = list(self.img_dir.parts)
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"

        self.label_dir = Path(*parts)

        self.images = sorted([
            p for p in self.img_dir.rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        ])

        if not self.images:
            raise RuntimeError(f"No images found in {self.img_dir}")

    def __len__(self):
        return len(self.images)

    def load_labels(self, path, W, H):
        boxes = []
        classes = []

        if path.exists():
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue

                c, cx, cy, w, h = map(float, line.split())

                boxes.append([
                    (cx - w / 2) * W,
                    (cy - h / 2) * H,
                    (cx + w / 2) * W,
                    (cy + h / 2) * H
                ])

                classes.append(int(c))

        return (
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(classes, dtype=torch.long)
        )

    def __getitem__(self, idx):
        img_path = self.images[idx]

        label_path = self.label_dir / img_path.relative_to(
            self.img_dir
        ).with_suffix(".txt")

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        W, H = image.size

        boxes, classes = self.load_labels(label_path, W, H)

        if self.augmentation is not None:
            image, boxes, classes = self.augmentation(
                image, boxes, classes
            )

        image, boxes = letterbox(image, boxes, self.imgsz)

        boxes.clamp_(0, self.imgsz)

        valid = (
            (boxes[:, 2] > boxes[:, 0]) &
            (boxes[:, 3] > boxes[:, 1])
        )

        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )

        return image, boxes[valid], classes[valid]


def collate_fn(batch):
    images, boxes, classes = zip(*batch)

    return torch.stack(images), list(boxes), list(classes)


def create_dataloader(data, split="train", imgsz=640,
                      batch_size=8, workers=4):

    config = load_data_config(data)

    augmentation = Augmentation() if split == "train" else None

    dataset = YOLODataset(
        img_dir=config[split],
        imgsz=imgsz,
        augmentation=augmentation
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(workers > 0),
        collate_fn=collate_fn
    )