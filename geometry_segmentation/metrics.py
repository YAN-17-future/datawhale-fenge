"""Foreground overlap scores for individual binary masks."""


def _binary_mask(mask, name):
    if not ((mask == 0) | (mask == 1)).all().item():
        hint = " 请先用 probabilities >= 0.5 将概率图二值化。" if name == "pred" else ""
        raise ValueError(f"{name} 必须是只含 0 和 1 的二值掩码。{hint}")
    return mask.bool()


def _foreground_counts(pred, target):
    if pred.shape != target.shape:
        raise ValueError("prediction and target masks must be the same shape")
    if pred.ndim != 2 and not (pred.ndim == 3 and pred.shape[0] == 1):
        raise ValueError("expected one mask with shape [H, W] or [1, H, W]")
    predicted_foreground = _binary_mask(pred, "pred")
    true_foreground = _binary_mask(target, "target")
    intersection = (predicted_foreground & true_foreground).sum().item()
    total = predicted_foreground.sum().item() + true_foreground.sum().item()
    return intersection, total


def mask_iou(pred, target):
    """Intersection over union for two binary masks. Two empty masks score 1."""
    intersection, total = _foreground_counts(pred, target)
    union = total - intersection
    return intersection / union if union else 1.0


def mask_dice(pred, target):
    """Twice the intersection over total foreground. Two empty masks score 1."""
    intersection, total = _foreground_counts(pred, target)
    return 2 * intersection / total if total else 1.0
