"""Figures shared by the offline lesson and the optional Oxford Pet exercise."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

INK = "#152C43"
MUTED = "#4B6377"
LINE = "#D3DFE5"
TEAL = "#00786F"
BLUE = "#335FBA"
ORANGE = "#CF5914"
PAPER = "#F0F5F7"
IGNORED = "#A0ADBC"
FONTS = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC",
         "WenQuanYi Zen Hei", "SimHei")
AVAILABLE = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((name for name in FONTS if name in AVAILABLE), None)


def label(chinese, english):
    """Keep charts legible on machines without Chinese fonts."""
    return chinese if FONT else english


def text(ax, x, y, value, size=14, color=INK, *, align="center", bold=False):
    ax.text(x, y, value, ha=align, va="center", color=color, fontsize=size,
            fontfamily=FONT or "DejaVu Sans", weight="bold" if bold else "normal")


def page(title, height):
    """Lay out a 1200-unit wide illustration with the origin at top left."""
    fig = plt.figure(figsize=(12, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.set_axis_off()
    ax.add_patch(Rectangle((30, 23), 6, 31, color=TEAL))
    text(ax, 52, 38, title, 20, align="left", bold=True)
    return fig, ax


def picture(ax, image, x, y, width, *, mask=False):
    panel = ax.inset_axes([x, y, width, width], transform=ax.transData)
    panel.imshow(image, interpolation="nearest", vmin=0, vmax=2,
                 cmap=ListedColormap([PAPER, INK, IGNORED]) if mask else None)
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_color(LINE)
    return panel


def alignment(image, mask):
    fig, ax = page(label("圆弧到了像素网格里是什么样？", "From a round edge to a pixel grid"), 394)
    rgb = image.permute(1, 2, 0).numpy()
    truth = mask[0].numpy()
    # Sample #12 has a circle on the left. Zoom in on its upper-left arc.
    active_columns = np.flatnonzero(truth.any(axis=0))
    col = int(active_columns[min(2, len(active_columns) - 1)])
    row = int(np.flatnonzero(truth[:, col])[0])
    left = max(0, min(col - 3, truth.shape[1] - 6))
    top = max(0, min(row - 2, truth.shape[0] - 6))
    detail = truth[top:top + 6, left:left + 6]
    overlay = rgb.copy()
    inside = truth.astype(bool)
    overlay[inside] = 0.65 * rgb[inside] + 0.35 * np.array([0.07, 0.80, 0.71])
    panels = [(rgb, label("原图", "Image"), "3 × 64 × 64"),
              (truth, label("二值掩码", "Binary mask"), "1 × 64 × 64"),
              (overlay, label("掩码叠加", "Mask overlay"), label("白框内有 36 个像素", "36 pixels in white box")),
              (detail, label("白框局部放大", "Mask detail"), label("0 背景     1 前景", "0 background    1 foreground"))]
    for index, (data, title, note) in enumerate(panels):
        x = 36 + index * 299
        text(ax, x + 116, 88, title, 15, bold=True)
        panel = picture(ax, data, x, 112, 232, mask=index in (1, 3))
        if index == 2:
            panel.contour(truth, levels=[0.5], colors=["#77FFF1"], linewidths=1.5)
            panel.add_patch(Rectangle((left - 0.5, top - 0.5), 6, 6, fill=False, ec="white", lw=1.7))
        if index == 3:
            for k in range(1, 6):
                panel.axhline(k - 0.5, color="white", lw=1)
                panel.axvline(k - 0.5, color="white", lw=1)
            for (y, x_pixel), value in np.ndenumerate(detail):
                text(panel, x_pixel, y, int(value), 13, "white" if value else MUTED)
        text(ax, x + 116, 366, note, 13, MUTED)
    return fig


def architecture(image, mask):
    """Draw TinySegmenter's two encoder skips and actual channel dimensions."""
    fig, ax = page(label("三尺度编码器与解码器", "Three-scale encoder and decoder"), 620)

    def arrow(points, *, skip=False):
        xs, ys = zip(*points)
        color = TEAL if skip else MUTED
        ax.plot(xs, ys, color=color, lw=1.8, ls=(0, (5, 4)) if skip else "-")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=16, color=color, lw=0, shrinkB=0))

    def block(x, y, side, depth, channels, color, tint):
        left, top = x - side / 2, y - side / 2
        for offset in range(depth, -1, -5):
            ax.add_patch(Rectangle((left + offset, top - offset * 0.55), side, side,
                                   facecolor=tint, edgecolor=color, lw=1.3))
        text(ax, x, y, f"{channels} ch", 13, color, bold=True)

    def concat(x, y, widths):
        ax.add_patch(Circle((x, y), 15, fc="white", ec=TEAL, lw=2, zorder=2.5))
        text(ax, x, y - 1, "C", 13, TEAL, bold=True)
        text(ax, x, y - 36, widths, 12, TEAL, bold=True)

    text(ax, 1165, 39, label("尺寸按高 × 宽标注，ch 表示通道数", "H × W  /  ch = channels"),
         12, MUTED, align="right")
    picture(ax, image.permute(1, 2, 0).numpy(), 32, 111, 104)
    picture(ax, mask[0].numpy(), 1064, 111, 104, mask=True)
    text(ax, 84, 90, label("RGB 输入", "RGB input"), 13, bold=True)
    text(ax, 84, 237, "3 × 64 × 64", 12, MUTED)
    text(ax, 1116, 90, label("输出示意", "Output sketch"), 13, bold=True)
    text(ax, 1116, 237, "1 × 64 × 64", 12, MUTED)

    block(250, 163, 102, 10, 8, BLUE, "#E6EEFF")
    block(422, 324, 82, 20, 16, BLUE, "#E6EEFF")
    block(600, 480, 68, 30, 24, "#725099", "#F0E8FA")
    block(780, 324, 82, 20, 16, TEAL, "#D9F2EE")
    block(936, 163, 102, 10, 8, TEAL, "#D9F2EE")
    for x, y, shape in [(255, 84, "64 × 64"), (430, 252, "32 × 32"),
                        (613, 539, "16 × 16"), (790, 394, "32 × 32"), (940, 84, "64 × 64")]:
        text(ax, x, y, shape, 13, bold=True)

    arrow([(138, 163), (197, 163)])
    arrow([(250, 216), (250, 324), (379, 324)])
    arrow([(422, 367), (422, 480), (564, 480)])
    arrow([(666, 480), (686, 480), (686, 340)])
    arrow([(780, 271), (780, 230), (837, 230), (837, 179)])
    arrow([(313, 163), (821, 163)], skip=True)
    arrow([(485, 324), (670, 324)], skip=True)
    concat(837, 163, "16 + 8")
    concat(686, 324, "24 + 16")
    arrow([(853, 163), (883, 163)])
    arrow([(702, 324), (737, 324)])
    arrow([(1000, 163), (1062, 163)])
    text(ax, 1031, 139, "1 × 1", 12, bold=True)
    text(ax, 1031, 188, "σ ≥ 0.5", 10, MUTED)
    text(ax, 561, 138, label("跳跃连接   ·   保留高分辨率细节", "Skip connection  ·  spatial detail"),
         13, TEAL, bold=True)
    text(ax, 574, 299, label("跳跃连接", "Skip"), 13, TEAL, bold=True)
    text(ax, 310, 298, label("池化 ÷2", "Pool ÷2"), 13, BLUE)
    text(ax, 488, 454, label("池化 ÷2", "Pool ÷2"), 13, BLUE)
    text(ax, 716, 433, label("上采样 ×2", "Upsample ×2"), 13, TEAL, align="left")
    text(ax, 861, 248, label("上采样 ×2", "Upsample ×2"), 13, TEAL, align="left")
    ax.plot([35, 1165], [562, 562], color=LINE)
    for x, color, caption in [(38, BLUE, label("编码卷积块", "Encoder block")),
                              (262, "#725099", label("瓶颈卷积块", "Bottleneck")),
                              (490, TEAL, label("解码卷积块", "Decoder block"))]:
        ax.add_patch(Rectangle((x, 584), 15, 15, color=color))
        text(ax, x + 26, 591, caption, 13, align="left")
    text(ax, 1164, 591, label("C  沿通道拼接，空间尺寸保持一致", "C  Concatenate channels at matching sizes"),
         13, TEAL, align="right", bold=True)
    return fig


def overlap_diagram():
    """Show the four outcomes for the same example as the hand calculation."""
    fig, ax = page(label("四个像素，算清 IoU 和 Dice", "IoU and Dice on four pixels"), 424)
    for x, title, cells in [
        (35, label("真实掩码", "Ground truth"), [1, 1, 0, 0]),
        (286, label("预测掩码", "Prediction"), [1, 0, 1, 0]),
        (548, label("逐像素对照", "Pixel outcomes"), ["TP", "FN", "FP", "TN"]),
    ]:
        text(ax, x + 94, 99, title, 15, bold=True)
        for index, cell in enumerate(cells):
            left = x + (index % 2) * 96
            top = 131 + (index // 2) * 96
            shade = {1: INK, 0: PAPER, "TP": TEAL, "FN": ORANGE, "FP": BLUE, "TN": PAPER}[cell]
            ax.add_patch(Rectangle((left, top), 92, 92, fc=shade))
            text(ax, left + 46, top + 46, str(cell), 21, MUTED if shade == PAPER else "white",
                 bold=True)
    text(ax, 254, 224, label("与", "vs"), 14, MUTED)
    ax.add_patch(FancyArrowPatch((485, 224), (537, 224), arrowstyle="-|>", mutation_scale=18,
                                 lw=2, color=MUTED))
    ax.plot([777, 777], [84, 327], color=LINE)
    text(ax, 817, 105, label("IoU   交集 ÷ 并集", "IoU   Intersection / union"),
         15, TEAL, align="left", bold=True)
    text(ax, 817, 155, "1 / (1 + 1 + 1) = 1/3", 18, align="left", bold=True)
    text(ax, 817, 241, label("Dice   两倍交集 ÷ 前景总数", "Dice   2 × overlap / total"),
         15, TEAL, align="left", bold=True)
    text(ax, 817, 291, "2 × 1 / (2 + 2) = 1/2", 18, align="left", bold=True)
    ax.plot([35, 1165], [349, 349], color=LINE)
    for i, (short, color, caption) in enumerate([
        ("TP", TEAL, label("命中前景", "True positive")),
        ("FN", ORANGE, label("漏分前景", "False negative")),
        ("FP", BLUE, label("误分背景", "False positive")),
        ("TN", MUTED, label("判对背景", "True negative")),
    ]):
        x = 56 + 292 * i
        text(ax, x, 385, short, 14, color, bold=True, align="left")
        text(ax, x + 49, 385, caption, 13, align="left")
    return fig


def learning_curves(history):
    """Plot raw epoch values, with independent vertical scales for loss and overlap."""
    fig, ax = page(label("每轮训练后，掩码有多接近真值？", "Training loss and validation overlap"), 485)
    epochs = np.arange(1, len(history) + 1)
    bce, iou, dice = np.asarray(history).T
    panels = [
        (84, label("训练集  /  逐像素损失", "Train  /  pixel loss"), [(bce, "BCE", INK, "o")]),
        (675, label("验证集  /  前景重合度", "Validation  /  overlap"),
         [(iou, "IoU", BLUE, "o"), (dice, "Dice", TEAL, "s")]),
    ]
    for x, title, traces in panels:
        text(ax, x, 96, title, 15, align="left", bold=True)
        chart = ax.inset_axes([x / 1200, 0.24, 455 / 1200, 0.465])
        chart.spines[:].set_visible(False)
        chart.grid(axis="y", color=LINE, linewidth=0.8)
        chart.set_axisbelow(True)
        chart.set_xticks(epochs)
        chart.set_xlim(0.78, len(epochs) + 0.22)
        chart.tick_params(axis="both", length=0, pad=7, colors=MUTED, labelsize=12)
        if len(traces) == 2:
            chart.set_yticks(np.arange(0, 1.01, 0.25))
            chart.set_ylim(-0.03, 1.04)
        else:
            chart.set_ylim(0, max(bce) * 1.13)
        for values, name, color, marker in traces:
            chart.plot(epochs, values, color=color, lw=2.5, marker=marker, ms=8,
                       mec="white", mew=1.2, ls="--" if name == "Dice" else "-", label=name)
        chart.legend(loc="lower left", ncol=2, frameon=False, fontsize=12, labelcolor="linecolor")
        text(ax, x + 227, 414, label("训练轮次", "Epoch"), 12, MUTED)
        summary = "      ".join(f"{name}   {values[0]:.4f} → {values[-1]:.4f}"
                                for values, name, _, _ in traces)
        text(ax, x + 227, 455, summary, 13, bold=True)
    return fig


def contrast_study(samples):
    """Follow the same foreground as its contrast changes."""
    fig, ax = page(label("只改变对比度，模型还能找到图形吗？",
                         "Can the model still find the shapes?"), 543)
    text(ax, 1165, 39, label("青线标出真实边界", "Teal line = true boundary"),
         13, TEAL, align="right")
    text(ax, 37, 200, label("原图", "Input"), 14, bold=True, align="left")
    text(ax, 37, 401, label("预测", "Output"), 14, bold=True, align="left")
    for i, (contrast, image, mask, pred, iou) in enumerate(samples):
        x = 147 + 262 * i
        text(ax, x + 92, 84, f"contrast = {contrast:g}", 14, bold=True)
        picture(ax, image.permute(1, 2, 0).numpy(), x, 107, 184)
        panel = picture(ax, pred[0].numpy().astype(int), x, 307, 184, mask=True)
        panel.contour(mask[0].numpy(), levels=[0.5], colors=["#12B4A3"], linewidths=1.7)
        text(ax, x + 92, 516, f"IoU   {iou:.4f}", 14, BLUE, bold=True)
    return fig


def loss_study(samples):
    """Compare both models on the first image of each of six matched groups."""
    fig, ax = page(label("换一种损失，哪些像素的预测变了？",
                         "Which predictions change with the loss?"), 685)
    text(ax, 1165, 39, label("青线标出真实边界", "Teal line = true boundary"),
         13, TEAL, align="right")
    for y, name in [(185, label("原图", "Input")), (365, "BCE"), (565, "Soft Dice")]:
        text(ax, 26, y, name, 13, bold=True, align="left")
    for index, (name, image, target, bce, dice) in enumerate(samples):
        x = 130 + 177 * index
        text(ax, x + 76, 83, name, 13, bold=True)
        picture(ax, image.permute(1, 2, 0).numpy(), x, 107, 152)
        for y, (pred, iou, _) in [(282, bce), (482, dice)]:
            panel = picture(ax, pred[0].numpy().astype(int), x, y, 152, mask=True)
            panel.contour(target[0].numpy(), levels=[0.5], colors=["#12B4A3"], linewidths=1.5)
            text(ax, x + 76, y + 174, f"IoU  {iou:.4f}", 12, BLUE, bold=True)
    return fig


def comparison(rows, *, pets=False):
    """Compare binary masks and pixel errors. Rows use the Pet experiment tuple format."""
    height = 173 + 224 * len(rows)
    title = (label("宠物照片中的分割误差", "Oxford Pet segmentation") if pets else
             label("几何图形的预测与误差", "Shape predictions and errors"))
    fig, ax = page(title, height)
    columns = [30, 252, 474, 696]
    for left, header in zip(columns, [label("原图", "Image"), label("真实掩码", "Ground truth"),
                                      label("预测掩码", "Prediction"), label("误差位置", "Errors")]):
        text(ax, left + 99, 91, header, 14, bold=True)
    text(ax, 941, 91, label("逐图指标", "Per-image scores"), 14, align="left", bold=True)
    for index, (iou, dice, image, target, valid, pred, name) in enumerate(rows):
        top = 119 + index * 224
        truth = target[0].bool().numpy()
        predicted = pred[0].bool().numpy()
        keep = valid[0].bool().numpy()
        missed = truth & ~predicted & keep
        extra = ~truth & predicted & keep
        rgb = image.permute(1, 2, 0).numpy()
        errors = rgb * 0.45
        errors[missed] = [1, 0.57, 0.11]
        errors[extra] = [0.30, 0.67, 1.0]
        errors[~keep] = [0.63, 0.68, 0.74]
        panels = (rgb, np.where(keep, truth, 2), np.where(keep, predicted, 2))
        for col, panel in enumerate(panels):
            picture(ax, panel, columns[col], top, 198, mask=col in (1, 2))
        view = picture(ax, errors, columns[3], top, 198)
        if (missed | extra).sum() == 1:
            y, x = np.argwhere(missed | extra)[0]
            view.add_patch(Circle((x, y), 3.4, fc="none", ec="white", lw=1.3))
        text(ax, 941, top + 17, name, 12 if pets else 14, align="left", bold=True)
        for offset, metric, score, color in [(62, "IoU", iou, BLUE), (102, "Dice", dice, TEAL)]:
            text(ax, 941, top + offset, metric, 13, color, align="left", bold=True)
            text(ax, 1162, top + offset, f"{score:.4f}", 17, color, align="right", bold=True)
        ax.plot([941, 1162], [top + 135] * 2, color=LINE)
        text(ax, 941, top + 166, f"FN  {missed.sum()}     FP  {extra.sum()}", 13, MUTED, align="left")
    legend = [("#FF911C", label("漏分  FN", "Missed  FN")), ("#4DABFF", label("误分  FP", "Extra  FP"))]
    if pets:
        legend.append((IGNORED, label("未分类区域", "Ignored")))
    for i, (color, title) in enumerate(legend):
        left = 36 + 222 * i
        ax.add_patch(Rectangle((left, height - 44), 17, 17, fc=color))
        text(ax, left + 29, height - 36, title, 13, align="left")
    return fig
