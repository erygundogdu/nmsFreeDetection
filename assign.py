import torch
import math


def box_ciou(bbox, gt, eps=1e-7):
    bbox = bbox[:, None, :]
    gt = gt[None, :, :]

    b1, b2 = bbox[..., :2], bbox[..., 2:]
    g1, g2 = gt[..., :2], gt[..., 2:]

    bwh = (b2 - b1).clamp(min=eps)
    gwh = (g2 - g1).clamp(min=eps)

    inter_wh = (
        torch.minimum(b2, g2) - torch.maximum(b1, g1)
    ).clamp(min=0)

    inter = inter_wh.prod(dim=-1)
    union = bwh.prod(dim=-1) + gwh.prod(dim=-1) - inter

    iou = inter / union.clamp(min=eps)

    bc = (b1 + b2) / 2
    gc = (g1 + g2) / 2

    rho2 = ((bc - gc) ** 2).sum(dim=-1)

    cwh = torch.maximum(b2, g2) - torch.minimum(b1, g1)
    c2 = (cwh ** 2).sum(dim=-1) + eps

    v = (4 / math.pi**2) * (
        torch.atan(gwh[..., 0] / gwh[..., 1]) -
        torch.atan(bwh[..., 0] / bwh[..., 1])
    ) ** 2

    with torch.no_grad():
        a = v / (1 - iou + v + eps)

    return iou - rho2 / c2 - a * v


@torch.no_grad()
def assign(bbox, cls_logits, grid, gt_boxes, gt_classes,
           topk=10, alpha=0.5, beta=6.0):

    B, N, _ = bbox.shape
    device = bbox.device

    fg_mask = torch.zeros(
        (B, N), dtype=torch.bool, device=device
    )

    matched_gt = torch.full(
        (B, N), -1, dtype=torch.long, device=device
    )

    for b in range(B):
        gt = gt_boxes[b]
        classes = gt_classes[b]

        if len(gt) == 0:
            continue

        s = cls_logits[b].float().sigmoid()[:, classes]
        u = box_ciou(bbox[b].float(), gt.float())
        alignment = s.pow(alpha) * u.clamp(min=0).pow(beta)

        x = grid[:, 0:1]
        y = grid[:, 1:2]

        inside = (
            (x >= gt[:, 0]) &
            (y >= gt[:, 1]) &
            (x <= gt[:, 2]) &
            (y <= gt[:, 3])
        )

        alignment = alignment.masked_fill(~inside, -1)

        values, indices = alignment.topk(min(topk, N), dim=0)

        candidates = torch.zeros_like(inside)
        candidates.scatter_(0, indices, values >= 0)

        scores = u.masked_fill(~candidates, -torch.inf)
        best_ciou, best_gt = scores.max(dim=1)

        fg_mask[b] = candidates.any(dim=1)
        matched_gt[b, fg_mask[b]] = best_gt[fg_mask[b]]

    return fg_mask, matched_gt