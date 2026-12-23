"""Export the saved lesson and its outputs without running any notebook cells."""

import argparse
from pathlib import Path
import re

from bs4 import BeautifulSoup
from latex2mathml.converter import convert
import nbformat
from nbconvert import HTMLExporter


LESSON = Path(__file__).with_name("geometry_segmentation.ipynb")
FIGURES = {
    "samples": "圆和矩形的原图、二值掩码、叠图和边缘像素",
    "structure": "三尺度编码器、解码器和两条跳跃连接",
    "hand-example": "用四个像素计算前景 IoU 和 Dice",
    "curves": "逐轮训练损失及验证集 IoU 和 Dice",
    "compare": "两张图的真值、预测和误差位置",
    "contrast": "同一张图在四种对比度下的预测",
    "challenge": "BCE 和 Soft Dice 在六组图上的预测",
}
MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.DOTALL)


def render_math(page):
    """Convert the lesson's inline and display formulas, leaving code alone."""
    for node in page.select(".jp-RenderedMarkdown"):
        for text in list(node.find_all(string=MATH)):
            if text.find_parent(["code", "pre", "math"]):
                continue
            start = 0
            for match in MATH.finditer(text):
                text.insert_before(text[start:match.start()])
                block, inline = match.groups()
                markup = convert(block or inline, display="block" if block else "inline")
                text.insert_before(BeautifulSoup(markup, "html.parser").math)
                start = match.end()
            text.replace_with(text[start:])


def export(source=LESSON, *, basic=False):
    """Create a single static page from this experiment's saved notebook."""
    source = Path(source)
    notebook = nbformat.read(source, as_version=4)
    if basic:
        for index, cell in enumerate(notebook.cells):
            if cell.get("id") == "loss-question":
                notebook.cells = notebook.cells[:index]
                break
        else:
            raise ValueError("找不到第 9 节的起始单元格，无法确定基础实验的范围。")

    expected = set(FIGURES)
    captions = []
    if basic:
        expected.remove("challenge")
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if any(out.output_type == "error" for out in cell.outputs):
            raise ValueError("有单元格报错，请修正后重新运行并保存。")
        if cell.execution_count is None:
            raise ValueError("有单元格尚未运行。运行后按 Ctrl+S 保存，只做了基础实验可加 --basic。")
        for out in cell.outputs:
            if "image/png" in out.get("data", {}):
                captions.append(FIGURES.get(cell.get("id"), "实验图"))
                expected.discard(cell.get("id"))

    if expected:
        missing = "、".join(FIGURES[key] for key in sorted(expected))
        raise ValueError(f"缺少实验图（{missing}），请重新运行对应单元格并保存。")

    html, _ = HTMLExporter().from_notebook_node(notebook)
    page = BeautifulSoup(html, "html.parser")
    # The lab template normally requests MathJax and RequireJS from a CDN.
    for tag in page.select("script, link, iframe, object, embed, base"):
        tag.decompose()
    page.html["lang"] = "zh-CN"
    page.title.string = "几何图形语义分割小实验"
    policy = page.new_tag("meta")
    policy["http-equiv"] = "Content-Security-Policy"
    policy["content"] = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:"
    page.head.insert(0, policy)
    render_math(page)
    if any(not img.get("src", "").startswith("data:image/") for img in page.select("img")):
        raise ValueError("发现未嵌入的图片，请检查 Notebook 中的图片来源。")
    for image, caption in zip(page.select(".jp-OutputArea img"), captions, strict=True):
        image["alt"] = caption

    folder = source.parent if source.parent.name == "outputs" else source.parent / "outputs"
    folder.mkdir(exist_ok=True)
    suffix = "-basic.html" if basic else ".html"
    target = folder / (source.stem + suffix)
    target.write_text(str(page), encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", type=Path, default=LESSON, help="已保存的实验 Notebook")
    parser.add_argument("--basic", action="store_true", help="只导出第 1 至 8 节")
    args = parser.parse_args()
    try:
        print(f"已导出 {export(args.notebook, basic=args.basic).resolve()}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
