import torch
from torchvision.ops import box_iou


@torch.no_grad()
def assign(bbox, cls_logits, grid, gt_boxes, gt_classes,
           topk=10, alpha=0.5, beta=6.0):

    B, N, _ = bbox.shape
    device = bbox.device

    fg_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    matched_gt = torch.full((B, N), -1, dtype=torch.long, device=device)

    for b in range(B):
        gt = gt_boxes[b]
        classes = gt_classes[b]

        if len(gt) == 0:
            continue

        s = cls_logits[b].sigmoid()[:, classes]
        u = box_iou(bbox[b], gt)

        alignment = s.pow(alpha) * u.pow(beta)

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

        scores = u.masked_fill(~candidates, -1)
        best_iou, best_gt = scores.max(dim=1)

        fg_mask[b] = best_iou >= 0
        matched_gt[b, fg_mask[b]] = best_gt[fg_mask[b]]

    return fg_mask, matched_gt