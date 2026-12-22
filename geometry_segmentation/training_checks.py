"""Sanity checks shared by the two training runs in the notebook."""

import math

import torch


def snapshot_parameters(model):
    """Copy trainable parameters only. BatchNorm buffers change even without a step."""
    return torch.nn.utils.parameters_to_vector(
        p.detach() for p in model.parameters() if p.requires_grad
    )


def check_training(model, initial, history, *, require_progress=False):
    """Check (mean loss, validation IoU, validation Dice) for each epoch."""
    if not history:
        raise ValueError("没有训练记录，请把 epochs 设为正整数。")
    if not all(math.isfinite(value) for row in history for value in row):
        raise RuntimeError("损失或验证指标出现 NaN 或 Inf，请检查输入和学习率。")
    current = snapshot_parameters(model)
    if not torch.isfinite(current).all():
        raise RuntimeError("模型参数出现 NaN 或 Inf，请检查梯度和学习率。")
    if torch.equal(initial, current):
        raise RuntimeError("可学习参数没有更新，请检查 loss.backward()、optimizer.step() 和学习率。")

    # The guided experiment may intentionally run for only one epoch.
    if require_progress:
        if len(history) < 2:
            raise RuntimeError("自动检查至少需要两轮训练。")
        first_loss, first_iou, _ = history[0]
        last_loss, last_iou, _ = history[-1]
        if last_loss >= first_loss:
            raise RuntimeError("默认实验的末轮训练损失没有低于首轮。")
        if last_iou <= first_iou:
            raise RuntimeError("默认实验的末轮验证 IoU 没有高于首轮。")
