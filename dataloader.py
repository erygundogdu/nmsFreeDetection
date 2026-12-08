import torch
import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF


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
    def __init__(self, root, split="train", imgsz=640,
                 augmentation=None):

        self.root = Path(root)
        self.imgsz = imgsz
        self.augmentation = augmentation

        self.img_dir = self.root / "images" / split
        self.label_dir = self.root / "labels" / split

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


def create_dataloader(root, split="train", imgsz=640,
                      batch_size=8, workers=4):

    augmentation = Augmentation() if split == "train" else None

    dataset = YOLODataset(
        root=root,
        split=split,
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