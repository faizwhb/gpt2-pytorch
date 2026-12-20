"""Training curves: read one or more runs' log.csv and write a self-contained HTML report.

The report has no dependencies (inline SVG + a little JavaScript, no plotting library):
four small-multiple line charts (loss, bits per byte, next-token accuracy, learning rate) against
tokens seen, with a hover crosshair and tooltip, a summary table, and the full data as tables.
write_png() renders the same report to a static image with headless Chrome; write_curves_svg() draws a
static figure of one run for the README.
"""

import csv
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_RUNS = 8  # one categorical color per run; more than this needs a different chart


def read_log(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def find_runs(out_root: Path) -> list[Path]:
    """Every out/<run>/ directory that has a log.csv."""
    return sorted(p.parent for p in Path(out_root).glob("*/log.csv"))


def write_report(run_dirs: list[Path], out_path: Path) -> Path:
    if not run_dirs:
        raise ValueError("no runs to plot (expected out/<run>/log.csv)")
    if len(run_dirs) > MAX_RUNS:
        raise ValueError(f"at most {MAX_RUNS} runs per report, got {len(run_dirs)}")
    runs = []
    for d in run_dirs:
        rows = read_log(Path(d) / "log.csv")
        if rows:
            runs.append({"name": Path(d).name, "rows": rows})
    if not runs:
        raise ValueError("the log.csv files are empty")

    data = json.dumps({"runs": runs}).replace("<", "\\u003c")  # no "<" at all inside the <script> block
    title = "Training curves: " + ", ".join(r["name"] for r in runs)
    page = TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def write_curves_svg(run_dir: Path, out_path: Path) -> Path:
    """A static figure of one run for the README: loss (train and val), next-token accuracy, learning rate."""
    import math

    rows = read_log(Path(run_dir) / "log.csv")
    xs = [r["tokens"] / 1e6 for r in rows]  # tokens seen, in millions
    x_max = xs[-1]
    BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
    parts = []
    add = parts.append

    def text(x, y, s, size=12, anchor="start", color=MUTED, weight="normal"):
        add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}">{html.escape(s)}</text>')

    def panel(x0, y0, w, h, title, y_ticks, y_of, y_label):
        text(x0, y0 - 12, title, 13, color=INK, weight="600")
        for v in y_ticks:
            add(f'<path d="M{x0},{y_of(v):.1f} H{x0 + w}" stroke="{GRID}" stroke-width="1"/>')
            text(x0 - 6, y_of(v) + 4, y_label(v), 11, "end")
        add(f'<path d="M{x0},{y0 + h} H{x0 + w}" stroke="#c3c2b7" stroke-width="1"/>')
        for t in range(0, int(x_max) + 1, 100):
            text(x0 + t / x_max * w, y0 + h + 16, f"{t}M" if t else "0", 11, "middle")
        text(x0 + w, y0 + h + 32, "tokens seen", 11, "end")

    def line(x0, w, ys, y_of, color, dash=None, width=2.5):
        pts = " ".join(f"{x0 + x / x_max * w:.1f},{y_of(y):.1f}" for x, y in zip(xs, ys))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{d}/>')

    # loss: log scale, train dashed under val solid
    PW, PH, TOP, GAP = 260, 200, 104, 66  # panel width and height; all three in one row
    LX, LY, LW, LH = 70, TOP, PW, PH
    lo, hi = 1.2, 12.0
    y_loss = lambda v: LY + (math.log(hi) - math.log(v)) / (math.log(hi) - math.log(lo)) * LH
    panel(LX, LY, LW, LH, "Loss (log scale)", [1.5, 2, 3, 5, 10], y_loss, lambda v: f"{v:g}")
    line(LX, LW, [r["val_loss"] for r in rows], y_loss, BLUE, width=3)
    line(LX, LW, [r["train_loss"] for r in rows], y_loss, ORANGE, "5 4", width=1.6)  # on top: it overlaps val
    first, last = rows[0], rows[-1]
    add(f'<circle cx="{LX}" cy="{y_loss(first["val_loss"]):.1f}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
    text(LX + 12, y_loss(first["val_loss"]) + 4, f"{first['val_loss']:.1f}: uniform guess over V tokens", 11, color=INK)
    ex = LX + LW
    add(f'<circle cx="{ex}" cy="{y_loss(last["val_loss"]):.1f}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
    text(ex, y_loss(last["val_loss"]) - 30, f"{last['val_loss']:.3f}", 13, "end", INK, "600")
    text(ex, y_loss(last["val_loss"]) - 14, "train ≈ val: no overfitting", 11, "end")
    # legend
    add(f'<path d="M{LX + 150},{LY + 40} H{LX + 174}" stroke="{BLUE}" stroke-width="3"/>')
    text(LX + 180, LY + 44, "validation", 12, color=INK)
    add(f'<path d="M{LX + 150},{LY + 60} H{LX + 174}" stroke="{ORANGE}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    text(LX + 180, LY + 64, "training", 12, color=INK)

    # accuracy
    AX, AY, AW, AH = LX + PW + GAP, TOP, PW, PH
    y_acc = lambda v: AY + (1 - v / 0.7) * AH
    panel(AX, AY, AW, AH, "Next-token accuracy (validation)", [0, 0.2, 0.4, 0.6], y_acc, lambda v: f"{v:.0%}")
    line(AX, AW, [r["val_acc"] for r in rows], y_acc, BLUE)
    add(f'<circle cx="{AX + AW}" cy="{y_acc(last["val_acc"]):.1f}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
    text(AX + AW, y_acc(last["val_acc"]) + 20, f"{last['val_acc']:.0%}", 13, "end", INK, "600")

    # learning rate
    RX, RY, RW, RH = AX + PW + GAP, TOP, PW, PH
    lr_max = max(r["lr"] for r in rows)
    y_lr = lambda v: RY + (1 - v / (lr_max * 1.1)) * RH
    panel(RX, RY, RW, RH, "Learning rate", [0, lr_max / 2, lr_max], y_lr, lambda v: "0" if v == 0 else f"{v:.0e}".replace("e-0", "e-"))
    line(RX, RW, [r["lr"] for r in rows], y_lr, MUTED)
    text(RX + 14, y_lr(lr_max * 0.3), "warmup (500 steps)", 11)
    text(RX + RW * 0.55, y_lr(lr_max * 0.6) - 8, "cosine decay", 11)
    text(RX + RW, y_lr(last["lr"]) - 8, f"{last['lr']:.0e}".replace("e-0", "e-"), 11, "end")

    W, H = RX + PW + 30, TOP + PH + 52
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-label="Training curves">'
           f'<rect width="{W}" height="{H}" rx="12" fill="#ffffff"/>'
           f'<text x="40" y="38" font-size="18" font-weight="600" fill="{INK}">Training the tiny model on TinyStories</text>'
           f'<text x="40" y="60" font-size="12" fill="{MUTED}">Evaluated every 250 steps on held-out validation text and on training text.</text>'
           + "".join(parts) + "</svg>\n")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return out_path


CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def write_png(html_path: Path, png_path: Path, width: int = 1150, scale: int = 2) -> Path:
    """Screenshot the report (light theme, data tables hidden) and trim the empty page below it."""
    from PIL import Image

    chrome = next((shutil.which(n) for n in CHROME_NAMES if shutil.which(n)), None)
    if chrome is None:
        raise RuntimeError(f"PNG export needs Chrome or Chromium on the PATH (looked for {', '.join(CHROME_NAMES)})")

    page = Path(html_path).read_text(encoding="utf-8")
    page = page.replace('<html lang="en">', '<html lang="en" data-theme="light">', 1)
    page = page.replace("</style>", "  details { display: none; }\n</style>", 1)
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        static = Path(tmp) / "static.html"
        static.write_text(page, encoding="utf-8")
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--force-device-scale-factor={scale}", f"--window-size={width},2400",
                        f"--screenshot={png_path.resolve()}", static.resolve().as_uri()],
                       check=True, capture_output=True, timeout=120)

    # Trim the bottom: keep everything down to the last row that isn't plain page background.
    img = Image.open(png_path).convert("RGB")
    background = img.getpixel((2, img.height - 2))
    pixels, bottom = img.load(), 0
    for y in range(img.height - 1, -1, -1):
        if any(pixels[x, y] != background for x in range(0, img.width, 4)):
            bottom = y
            break
    img.crop((0, 0, img.width, min(img.height, bottom + 24 * scale))).save(png_path, optimize=True)
    return png_path


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    color-scheme: light;
    --page: #f9f9f7; --surface-1: #fcfcfb;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #898781;
    --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
    --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a; --series-4: #eda100;
    --series-5: #e87ba4; --series-6: #008300; --series-7: #6250d6; --series-8: #e34948;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) {
      color-scheme: dark;
      --page: #0d0d0d; --surface-1: #1a1a19;
      --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
      --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
      --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
      --series-5: #d55181; --series-6: #008300; --series-7: #9085e9; --series-8: #e66767;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
    --series-5: #d55181; --series-6: #008300; --series-7: #9085e9; --series-8: #e66767;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--page); color: var(--text-primary);
         font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
  .sub { color: var(--text-secondary); margin: 0 0 16px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 0 0 16px; color: var(--text-secondary); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .key { width: 18px; height: 0; border-top: 2px solid currentColor; display: inline-block; }
  .key.dashed { border-top-style: dashed; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 16px; }
  .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 14px 14px 8px; position: relative; }
  .card h2 { font-size: 14px; font-weight: 600; margin: 0; }
  .card p { margin: 2px 0 6px; color: var(--text-secondary); font-size: 12px; }
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  svg:focus { outline: 2px solid var(--axis); outline-offset: 2px; border-radius: 4px; }
  .tick { fill: var(--text-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .tooltip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
             border-radius: 6px; padding: 6px 8px; font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.12);
             white-space: nowrap; display: none; z-index: 2; }
  .tooltip .x { color: var(--text-secondary); margin-bottom: 2px; }
  .tooltip .row { display: flex; align-items: center; gap: 6px; }
  .tooltip strong { font-variant-numeric: tabular-nums; }
  .tooltip .name { color: var(--text-secondary); }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--text-secondary); font-weight: 600; }
  .summary { margin: 0 0 20px; overflow-x: auto; }
  details { margin-top: 24px; }
  summary { cursor: pointer; color: var(--text-secondary); }
  details .scroll { overflow-x: auto; margin-top: 8px; }
  details h3 { font-size: 13px; margin: 16px 0 4px; }
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <p class="sub">Evaluated every few hundred steps on 50 random train and val batches. x-axis: tokens seen.</p>
  <div class="summary"><table id="summary"></table></div>
  <div class="legend" id="legend"></div>
  <div class="grid" id="charts"></div>
  <details>
    <summary>Data tables</summary>
    <div id="tables"></div>
  </details>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
  const { runs } = JSON.parse(document.getElementById("data").textContent);
  const color = i => `var(--series-${i + 1})`;
  const fmtTokens = v => v >= 1e9 ? (v / 1e9).toFixed(v % 1e9 ? 1 : 0) + "B" : v >= 1e6 ? Math.round(v / 1e6) + "M"
                       : v >= 1e3 ? Math.round(v / 1e3) + "K" : String(Math.round(v));
  const pct = v => (v * 100).toFixed(1) + "%";
  const num = d => v => v.toFixed(d);
  const sci = v => v === 0 ? "0" : v.toExponential(1);

  const el = (tag, attrs = {}, parent) => {
    const ns = ["svg", "path", "line", "text", "rect", "circle", "g"].includes(tag) ? "http://www.w3.org/2000/svg" : null;
    const e = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k === "text" ? (e.textContent = v) : e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };

  // ---- summary table (final eval of each run) ----
  const summary = document.getElementById("summary");
  const head = el("tr", {}, el("thead", {}, summary));
  ["Run", "Steps", "Tokens", "Val loss", "Val perplexity", "Val bits/byte", "Next-token accuracy"].forEach(h => el("th", { text: h }, head));
  const sbody = el("tbody", {}, summary);
  runs.forEach(r => {
    const last = r.rows[r.rows.length - 1];
    const tr = el("tr", {}, sbody);
    [r.name, String(last.step), fmtTokens(last.tokens), last.val_loss.toFixed(3), last.val_ppl.toFixed(2),
     last.val_bits_per_byte.toFixed(3), pct(last.val_acc)].forEach(v => el("td", { text: v }, tr));
  });

  // ---- legend ----
  const legend = document.getElementById("legend");
  runs.forEach((r, i) => {
    const s = el("span", {}, legend);
    el("i", { class: "key", style: `color:${color(i)}` }, s);
    s.appendChild(document.createTextNode(r.name));
  });
  const solid = el("span", {}, legend); el("i", { class: "key" }, solid); solid.appendChild(document.createTextNode("validation"));
  const dashed = el("span", {}, legend); el("i", { class: "key dashed" }, dashed); dashed.appendChild(document.createTextNode("train"));

  // ---- scales and ticks ----
  function niceTicks(min, max, count) {
    const raw = (max - min) / count, mag = 10 ** Math.floor(Math.log10(raw)), err = raw / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
    return ticks;
  }
  function logTicks(min, max) {
    for (const mults of [[1], [1, 2, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9]]) {
      const ticks = [];
      for (let k = Math.floor(Math.log10(min)); k <= Math.ceil(Math.log10(max)); k++)
        mults.forEach(m => { const v = m * 10 ** k; if (v >= min && v <= max) ticks.push(+v.toPrecision(12)); });
      if (ticks.length >= 3) return ticks;
    }
    return [min, max];
  }

  // ---- one line chart ----
  const CHARTS = [
    { title: "Loss", note: "next-token cross-entropy (nats), log scale; train (dashed) on top of val means no overfitting", log: true, fmt: num(3),
      series: [["val_loss", false], ["train_loss", true]] },
    { title: "Validation bits per byte", note: "the same loss per UTF-8 byte of text, log scale", log: true, fmt: num(3),
      series: [["val_bits_per_byte", false]] },
    { title: "Validation next-token accuracy", note: "how often the top prediction is the true next token", log: false,
      fmt: pct, tickFmt: v => Math.round(v * 100) + "%", zero: true, series: [["val_acc", false]] },
    { title: "Learning rate", note: "at each eval step: warmup, then decay", log: false, fmt: sci, tickFmt: sci, zero: true,
      series: [["lr", false]] },
  ];

  function lineChart(spec) {
    const card = el("div", { class: "card" }, document.getElementById("charts"));
    el("h2", { text: spec.title }, card);
    el("p", { text: spec.note }, card);
    const W = 520, H = 250, m = { l: 56, r: 14, t: 10, b: 30 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, tabindex: "0", role: "img",
                            "aria-label": `${spec.title} against tokens seen. Use the arrow keys to read values.` }, card);
    const tip = el("div", { class: "tooltip" }, card);

    const lines = [];
    runs.forEach((r, ri) => spec.series.forEach(([key, isTrain]) => {
      const pts = r.rows.filter(row => Number.isFinite(row[key]) && (!spec.log || row[key] > 0)).map(row => [row.tokens, row[key]]);
      if (pts.length) lines.push({ name: r.name + (spec.series.length > 1 ? (isTrain ? " · train" : " · val") : ""), ri, isTrain, pts });
    }));
    const xs = [...new Set(lines.flatMap(l => l.pts.map(p => p[0])))].sort((a, b) => a - b);
    const ys = lines.flatMap(l => l.pts.map(p => p[1]));
    let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    if (spec.log) { y0 /= 1.1; y1 *= 1.1; } else { y0 = spec.zero ? 0 : y0; y1 = y1 * 1.05 || 1; }
    const x1 = Math.max(...xs) || 1;
    const X = v => m.l + (v / x1) * (W - m.l - m.r);
    const Y = spec.log ? v => m.t + (Math.log(y1) - Math.log(v)) / (Math.log(y1) - Math.log(y0)) * (H - m.t - m.b)
                       : v => m.t + (y1 - v) / (y1 - y0) * (H - m.t - m.b);

    // grid + ticks (recessive hairlines)
    const yTicks = spec.log ? logTicks(y0, y1) : niceTicks(y0, y1, 4);
    const tickFmt = spec.tickFmt || (v => +v.toPrecision(3) + "");
    yTicks.forEach(v => {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 }, svg);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick", text: tickFmt(v) }, svg);
    });
    niceTicks(0, x1, 5).forEach(v => {
      el("text", { x: X(v), y: H - 8, "text-anchor": "middle", class: "tick", text: fmtTokens(v) }, svg);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1 }, svg);

    // series: 2px lines, round joins; train dashed so identity never rests on color alone
    lines.forEach(l => el("path", {
      d: l.pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(""),
      fill: "none", stroke: color(l.ri), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
      "stroke-dasharray": l.isTrain ? "5 4" : "none", opacity: l.isTrain ? 0.85 : 1 }, svg));

    // hover layer: crosshair snaps to the nearest eval point; one tooltip lists every series there
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, svg);
    const dots = lines.map(l => el("circle", { r: 4, fill: color(l.ri), stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    let current = -1;

    function show(i) {
      current = i;
      const x = xs[i];
      cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("visibility", "visible");
      tip.replaceChildren();
      const step = runs.flatMap(r => r.rows).find(row => row.tokens === x);
      el("div", { class: "x", text: `${fmtTokens(x)} tokens` + (step ? ` · step ${step.step}` : "") }, tip);
      lines.forEach((l, li) => {
        const p = l.pts.find(p => p[0] === x);
        if (!p) { dots[li].setAttribute("visibility", "hidden"); return; }
        dots[li].setAttribute("cx", X(p[0])); dots[li].setAttribute("cy", Y(p[1])); dots[li].setAttribute("visibility", "visible");
        const row = el("div", { class: "row" }, tip);
        el("i", { class: "key" + (l.isTrain ? " dashed" : ""), style: `color:${color(l.ri)}` }, row);
        el("strong", { text: spec.fmt(p[1]) }, row);
        el("span", { class: "name", text: l.name }, row);
      });
      tip.style.display = "block";
      const box = svg.getBoundingClientRect(), cbox = card.getBoundingClientRect(), scale = box.width / W;
      const left = box.left - cbox.left + X(x) * scale + 14;  // to the right of the crosshair, flipped if no room
      tip.style.left = (left + tip.offsetWidth > card.clientWidth - 8 ? left - tip.offsetWidth - 28 : left) + "px";
      tip.style.top = (box.top - cbox.top + m.t * scale) + "px";
    }
    function hide() {
      current = -1; tip.style.display = "none"; cross.setAttribute("visibility", "hidden");
      dots.forEach(d => d.setAttribute("visibility", "hidden"));
    }
    function nearest(evt) {
      const box = svg.getBoundingClientRect(), vx = (evt.clientX - box.left) * W / box.width;
      let best = 0;
      xs.forEach((x, i) => { if (Math.abs(X(x) - vx) < Math.abs(X(xs[best]) - vx)) best = i; });
      return best;
    }
    hit.addEventListener("pointermove", e => show(nearest(e)));
    hit.addEventListener("pointerleave", hide);
    svg.addEventListener("keydown", e => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        show(Math.max(0, Math.min(xs.length - 1, (current < 0 ? (e.key === "ArrowRight" ? -1 : xs.length) : current) + (e.key === "ArrowRight" ? 1 : -1))));
      } else if (e.key === "Escape") hide();
    });
    svg.addEventListener("blur", hide);
  }
  CHARTS.forEach(lineChart);

  // ---- full data tables (every value, no hover needed) ----
  const tables = document.getElementById("tables");
  const cols = [["step", v => String(v)], ["tokens", fmtTokens], ["lr", sci], ["train_loss", num(4)], ["val_loss", num(4)],
                ["val_ppl", num(2)], ["val_bits_per_byte", num(4)], ["val_acc", pct]];
  runs.forEach(r => {
    el("h3", { text: r.name }, tables);
    const t = el("table", {}, el("div", { class: "scroll" }, tables));
    const hr = el("tr", {}, el("thead", {}, t));
    cols.forEach(([c]) => el("th", { text: c }, hr));
    const tb = el("tbody", {}, t);
    r.rows.forEach(row => { const tr = el("tr", {}, tb); cols.forEach(([c, f]) => el("td", { text: f(row[c]) }, tr)); });
  });
})();
</script>
</body>
</html>
"""
