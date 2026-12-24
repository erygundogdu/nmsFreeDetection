import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF
from tqdm import tqdm

from model import Detector
from postprocess import postprocess


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--name", type=str, default="exp")

    return parser.parse_args()


def preprocess(image, imgsz):
    W, H = image.size

    scale = min(imgsz / W, imgsz / H)

    nw = max(1, round(W * scale))
    nh = max(1, round(H * scale))

    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)

    px = (imgsz - nw) // 2
    py = (imgsz - nh) // 2

    canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    canvas.paste(resized, (px, py))

    tensor = TF.to_tensor(canvas)

    tensor = TF.normalize(
        tensor,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )

    return tensor.unsqueeze(0), (nw / W, nh / H), (px, py)


def restore_boxes(boxes, scale, padding, W, H):
    sx, sy = scale
    px, py = padding

    boxes = boxes.clone()

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / sx
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / sy

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, H)

    return boxes


def draw_detections(image, detections):
    draw = ImageDraw.Draw(image)

    for det in detections.tolist():
        x1, y1, x2, y2, conf, cls = det

        if x2 <= x1 or y2 <= y1:
            continue

        label = f"{int(cls)}: {conf:.2f}"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="lime",
            width=2
        )

        draw.text(
            (x1, max(0, y1 - 14)),
            label,
            fill="lime"
        )

    return image


@torch.inference_mode()
def inference(args):
    device = torch.device(args.device)

    if args.imgsz <= 0 or args.imgsz % 32 != 0:
        raise ValueError("Image size must be divisible by 32")

    checkpoint = torch.load(
        args.weights,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["args"]

    model = Detector(
        nc=config["nc"],
        hidden=config["hidden"],
        pretrained=False,
        use_fpn=config.get("use_fpn", False)
    )

    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    source = Path(args.source)
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    if source.is_file():
        paths = [source]
    elif source.is_dir():
        paths = sorted([
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        ])
    else:
        raise FileNotFoundError(source)

    if not paths:
        raise RuntimeError("No images found")

    save_dir = Path("runs/inference") / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    progress = tqdm(paths, desc="Inference", dynamic_ncols=True)

    for path in progress:

        with Image.open(path) as img:
            image = img.convert("RGB")

        W, H = image.size

        tensor, scale, padding = preprocess(image, args.imgsz)
        tensor = tensor.to(device)

        preds = model(tensor)

        detections = postprocess(
            preds,
            model.head.strides,
            conf_thres=args.conf,
            iou_thres=args.iou,
            max_det=args.max_det
        )[0].cpu()

        detections[:, :4] = restore_boxes(
            detections[:, :4],
            scale,
            padding,
            W,
            H
        )

        image = draw_detections(image, detections)

        relative_path = (
            path.relative_to(source)
            if source.is_dir() else Path(path.name)
        )

        output_path = save_dir / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image.save(output_path)

        progress.set_postfix(
            detections=len(detections)
        )

    print(f"Results saved to {save_dir}")


if __name__ == "__main__":
    inference(parse_args())
