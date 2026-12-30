import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from assign import box_ciou


class DetectionLoss(nn.Module):
    def __init__(self, box_weight=7.5, cls_weight=0.5):
        super().__init__()

        self.box_weight = box_weight
        self.cls_weight = cls_weight

    def forward(self, bbox, cls_logits, gt_boxes,
                gt_classes, fg_mask, matched_gt):

        B, N, nc = cls_logits.shape

        cls_target = torch.zeros_like(cls_logits)
        box_loss = bbox.sum() * 0.0

        num_pos = fg_mask.sum()
        if self.training and dist.is_initialized():
            # DDP averages gradients, so normalize by the global mean count.
            dist.all_reduce(num_pos)
            num_pos = num_pos.clamp(min=1) / dist.get_world_size()
        else:
            num_pos = num_pos.clamp(min=1)

        for b in range(B):
            mask = fg_mask[b]

            if not mask.any():
                continue

            indices = matched_gt[b, mask]

            pred = bbox[b, mask]
            target = gt_boxes[b][indices]
            classes = gt_classes[b][indices]

            ciou = box_ciou(pred.float(), target.float()).diag()

            box_loss = box_loss + (1.0 - ciou).sum()

            cls_target[b, mask, classes] = 1.0

        box_loss = box_loss / num_pos

        cls_loss = F.binary_cross_entropy_with_logits(
            cls_logits, cls_target, reduction="sum"
        ) / num_pos

        

        total_loss = (
            self.box_weight * box_loss +
            self.cls_weight * cls_loss
        )

        return total_loss, box_loss, cls_loss