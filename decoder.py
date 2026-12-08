import torch
import torch.nn.functional as F


def decode(fm, stride):
    B, C, H, W = fm.shape

    y, x = torch.meshgrid(
        torch.arange(H, device=fm.device),
        torch.arange(W, device=fm.device),
        indexing="ij"
    )

    x = x + 0.5
    y = y + 0.5

    dist = F.softplus(fm[:, :4])

    x1 = x - dist[:, 0]
    y1 = y - dist[:, 1]
    x2 = x + dist[:, 2]
    y2 = y + dist[:, 3]

    bbox = torch.stack([x1, y1, x2, y2], dim=-1)
    bbox = bbox.reshape(B, H * W, 4) * stride

    cls_logits = fm[:, 4:].flatten(2).transpose(1, 2)

    grid = torch.stack([x, y], dim=-1)
    grid = grid.reshape(H * W, 2) * stride

    return bbox, cls_logits, grid


def decode_multiscale(preds, strides):
    boxes = []
    logits = []
    grids = []

    for fm, stride in zip(preds, strides):
        bbox, cls_logits, grid = decode(fm, stride)

        boxes.append(bbox)
        logits.append(cls_logits)
        grids.append(grid)

    return (
        torch.cat(boxes, dim=1),
        torch.cat(logits, dim=1),
        torch.cat(grids, dim=0)
    )