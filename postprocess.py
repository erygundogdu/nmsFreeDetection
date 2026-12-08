import torch
from torchvision.ops import batched_nms
from decoder import decode_multiscale


@torch.no_grad()
def postprocess(preds, strides, conf_thres=0.25,
                iou_thres=0.45, max_det=300):

    bbox, cls_logits, _ = decode_multiscale(preds, strides)

    probabilities = cls_logits.sigmoid()
    results = []

    for b in range(bbox.shape[0]):

        scores, classes = probabilities[b].max(dim=-1)

        mask = scores >= conf_thres

        boxes = bbox[b][mask]
        scores = scores[mask]
        classes = classes[mask]

        keep = batched_nms(
            boxes, scores, classes, iou_thres
        )[:max_det]

        detections = torch.cat([
            boxes[keep],
            scores[keep, None],
            classes[keep, None].float()
        ], dim=1)

        results.append(detections)

    return results