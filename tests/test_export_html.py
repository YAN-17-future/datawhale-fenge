import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bs4 import BeautifulSoup
import nbformat
from nbformat import v4
from PIL import Image

from geometry_segmentation.export_html import FIGURES, export


class TestOfflineExport(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "我的练习.ipynb"
        image = BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="PNG")
        png = base64.b64encode(image.getvalue()).decode()
        self.nb = v4.new_notebook()
        self.nb.cells.append(v4.new_markdown_cell("# 我的练习\n\n概率 $p_i$ 和 `$literal$`"))
        for key in FIGURES:
            if key == "challenge":
                self.nb.cells.append(v4.new_markdown_cell(
                    r"$$\frac{1}{2}$$", id="loss-question"
                ))
            self.nb.cells.append(v4.new_code_cell(
                "raise RuntimeError('导出时不应执行代码')", id=key, execution_count=1,
                outputs=[v4.new_output("display_data", data={"image/png": png})],
            ))
        self.nb.cells[-1].outputs.append(v4.new_output("stream", text="改过参数后的结果"))

    def test_preserves_saved_outputs_and_renders_math_offline(self):
        nbformat.write(self.nb, self.source)
        original = self.source.read_bytes()
        target = export(self.source)
        self.assertEqual(target, self.source.parent / "outputs" / "我的练习.html")
        self.assertEqual(self.source.read_bytes(), original)
        page = BeautifulSoup(target.read_text(encoding="utf-8"), "html.parser")
        self.assertTrue(page.h1.get_text().startswith("我的练习"))
        self.assertIn("改过参数后的结果", page.get_text())
        self.assertIn("$literal$", page.code.get_text())
        self.assertIsNotNone(page.select_one("math msub"))
        self.assertIsNotNone(page.select_one("math[display=block] mfrac"))
        self.assertFalse(page.select("script, link, iframe"))
        self.assertEqual([img["alt"] for img in page.select("img")], list(FIGURES.values()))
        self.assertTrue(all(img["src"].startswith("data:image/png") for img in page.select("img")))

    def test_basic_skips_unfinished_optional_cells(self):
        self.nb.cells[-1].execution_count = None
        nbformat.write(self.nb, self.source)
        with self.assertRaisesRegex(ValueError, "尚未运行"):
            export(self.source)
        target = export(self.source, basic=True)
        page = BeautifulSoup(target.read_text(encoding="utf-8"), "html.parser")
        self.assertEqual(len(page.select("img")), 6)
        self.assertNotIn("改过参数后的结果", page.get_text())
        self.assertTrue(target.name.endswith("-basic.html"))

    def test_incomplete_or_failed_runs_do_not_replace_a_good_export(self):
        nbformat.write(self.nb, self.source)
        target = export(self.source)
        saved = target.read_bytes()
        self.nb.cells[1].outputs = []
        nbformat.write(self.nb, self.source)
        with self.assertRaisesRegex(ValueError, "缺少实验图"):
            export(self.source)
        self.nb.cells[1].outputs = [v4.new_output("error", ename="ValueError", evalue="test")]
        nbformat.write(self.nb, self.source)
        with self.assertRaisesRegex(ValueError, "报错"):
            export(self.source)
        self.assertEqual(target.read_bytes(), saved)

    def test_basic_requires_the_optional_section_marker(self):
        self.nb.cells = [cell for cell in self.nb.cells if cell.id != "loss-question"]
        nbformat.write(self.nb, self.source)
        with self.assertRaisesRegex(ValueError, "第 9 节"):
            export(self.source, basic=True)
