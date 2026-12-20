import importlib.util
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from gpt.plotting import CHROME_NAMES, MAX_RUNS, find_runs, read_log, write_curves_svg, write_png, write_report
from gpt.training.trainer import LOG_COLUMNS


def write_log(run_dir: Path, rows: list[list[float]]):
    run_dir.mkdir(parents=True)
    lines = [",".join(LOG_COLUMNS)] + [",".join(map(str, r)) for r in rows]
    (run_dir / "log.csv").write_text("\n".join(lines) + "\n")


ROWS = [[0, 0, 2e-6, 10.9, 10.9, 54000.0, 15.7, 3.88, 0.0],
        [250, 8_192_000, 5e-4, 3.2, 3.2, 24.5, 4.6, 1.15, 0.37]]


class TestPlotting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def embedded_data(self, page: str) -> dict:
        raw = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
        return json.loads(raw)

    def test_read_log(self):
        write_log(self.out / "a", ROWS)
        rows = read_log(self.out / "a" / "log.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["val_loss"], 3.2)
        self.assertEqual(set(rows[0]), set(LOG_COLUMNS))  # the plot reads exactly what the trainer writes

    def test_report_contains_every_run(self):
        write_log(self.out / "tiny", ROWS)
        write_log(self.out / "tiny_8L", ROWS[:1])
        path = write_report(find_runs(self.out), self.out / "report.html")
        page = path.read_text()
        data = self.embedded_data(page)
        self.assertEqual([r["name"] for r in data["runs"]], ["tiny", "tiny_8L"])
        self.assertEqual(data["runs"][0]["rows"][1]["tokens"], 8_192_000)
        self.assertIn("<title>Training curves: tiny, tiny_8L</title>", page)

    def test_run_names_cannot_break_the_page(self):
        name = "x<script>alert(1)<\\script><b>"  # a directory name can't contain "/", so no "</" possible here
        write_log(self.out / name, ROWS)
        page = write_report([self.out / name], self.out / "r.html").read_text()
        self.assertNotIn("<script>alert", page)  # never inserted as markup
        self.assertIn("x&lt;script&gt;alert(1)", page)  # escaped in the title
        self.assertEqual(self.embedded_data(page)["runs"][0]["name"], name)  # intact in the data (rendered via textContent)

    def test_errors(self):
        with self.assertRaises(ValueError):
            write_report([], self.out / "r.html")
        for i in range(MAX_RUNS + 1):
            write_log(self.out / f"run{i}", ROWS)
        with self.assertRaises(ValueError):
            write_report(find_runs(self.out), self.out / "r.html")


    def test_curves_svg(self):
        """The README figure: valid SVG with the loss (with its unit), accuracy and learning-rate panels."""
        import xml.dom.minidom

        write_log(self.out / "tiny", ROWS)
        svg = write_curves_svg(self.out / "tiny", self.out / "img" / "curves.svg").read_text()
        xml.dom.minidom.parseString(svg)
        for expected in ("nats per token", "Next-token accuracy", "Learning rate", "validation", "training"):
            self.assertIn(expected, svg)

    @unittest.skipUnless(any(shutil.which(n) for n in CHROME_NAMES), "no Chrome/Chromium for PNG export")
    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow not installed (optional: pip install -e .[png])")
    def test_png_export(self):
        from PIL import Image

        write_log(self.out / "tiny", ROWS)
        report = write_report([self.out / "tiny"], self.out / "r.html")
        png = write_png(report, self.out / "img" / "curves.png", width=900, scale=1)
        with Image.open(png) as img:
            self.assertEqual(img.width, 900)
            self.assertTrue(400 < img.height < 2400)  # cropped below the charts, not the full 2400px window


if __name__ == "__main__":
    unittest.main()
