"""Differentiable foreground overlap for the optional binary loss exercise."""


def soft_dice_loss(logits, targets):
    """Compute soft Dice per image, then average the losses over the batch."""
    if logits.shape != targets.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("expected matching [B, 1, H, W] tensors")
    probabilities = logits.sigmoid().flatten(1)
    targets = targets.flatten(1)
    intersection = (probabilities * targets).sum(dim=1)
    total = probabilities.sum(dim=1) + targets.sum(dim=1)
    smooth = 1e-6
    return (1 - (2 * intersection + smooth) / (total + smooth)).mean()
