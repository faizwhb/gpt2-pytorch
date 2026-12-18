"""Draw the three architecture diagrams used in the README, as plain (hand-editable) SVG files.

    artifacts/architecture_overview.svg   the whole model: embeddings -> n_layer blocks -> output head
    artifacts/attention.svg               multi-head causal self-attention, step by step with tensor shapes
    artifacts/input_output.svg            token ids -> embeddings, and hidden state -> logits -> next token

Usage: python scripts/draw_diagrams.py [--out artifacts]
The example numbers in input_output.svg (token ids, probabilities) come from the trained tiny model.
"""

import argparse
from html import escape
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "artifacts"))
OUT = Path(parser.parse_args().out)
OUT.mkdir(parents=True, exist_ok=True)

STYLE = """
<style>
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 14px; fill: #0b0b0b; }
  .t { font-size: 18px; font-weight: 600; }
  .b { font-weight: 600; }
  .s { font-size: 12px; fill: #52514e; }
  .m { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; fill: #52514e; }
  .mb { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; fill: #0b0b0b; }
  .tie { fill: #6250d6; font-size: 12px; }
  .bg { fill: #ffffff; }
  .data { fill: #ffffff; stroke: #c3c2b7; stroke-width: 1.5; }
  .emb { fill: #e8f1fc; stroke: #2a78d6; stroke-width: 1.5; }
  .pos { fill: #e3f6ef; stroke: #1baf7a; stroke-width: 1.5; }
  .att { fill: #fdeee6; stroke: #eb6834; stroke-width: 1.5; }
  .attl { fill: #fff8f4; stroke: #eb6834; stroke-width: 1.5; }
  .mlp { fill: #fdf3d8; stroke: #eda100; stroke-width: 1.5; }
  .ln { fill: #f3f2ef; stroke: #898781; stroke-width: 1.5; }
  .out { fill: #efedfb; stroke: #6250d6; stroke-width: 1.5; }
  .frame { fill: #fbfbfa; stroke: #c3c2b7; stroke-width: 1.5; stroke-dasharray: 6 4; }
  .a { stroke: #52514e; stroke-width: 1.5; fill: none; marker-end: url(#ah); }
  .at { stroke: #6250d6; stroke-width: 1.5; fill: none; stroke-dasharray: 5 4; marker-end: url(#aht); }
  .res { stroke: #c3c2b7; stroke-width: 6; fill: none; stroke-linecap: round; }
</style>
<defs>
  <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker>
  <marker id="aht" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#6250d6"/></marker>
</defs>
"""


class SVG:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.title = title

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, cls, rx=8):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"/>')

    def text(self, x, y, s, cls="", anchor="middle", extra=""):
        c = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x}" y="{y}" text-anchor="{anchor}"{c}{extra}>{escape(s)}</text>')

    def path(self, d, cls="a"):
        self.add(f'<path d="{d}" class="{cls}"/>')

    def plus(self, cx, cy, r=13):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="#52514e" stroke-width="1.5"/>')
        self.add(f'<path d="M{cx - 7},{cy} H{cx + 7} M{cx},{cy - 7} V{cy + 7}" stroke="#52514e" stroke-width="1.8"/>')

    def save(self, name):
        body = "\n".join(self.parts)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{escape(self.title)}">\n'
               f'<title>{escape(self.title)}</title>{STYLE}\n'
               f'<rect width="{self.w}" height="{self.h}" rx="12" class="bg"/>\n{body}\n</svg>\n')
        (OUT / name).write_text(svg, encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------------------------------------
d = SVG(800, 930, "GPT-2 architecture overview")
d.text(40, 38, "GPT-2 architecture (the GPT class in gpt/model/)", "t", "start")
d.text(40, 60, "B batch · T sequence length · C width (n_embd) · V vocabulary (50,257)", "s", "start")
d.text(40, 76, "tiny: C = 384, 6 blocks, 6 heads, T ≤ 256    ·    GPT-2 small: C = 768, 12 blocks, 12 heads, T ≤ 1024", "s", "start")

# inputs
d.rect(140, 100, 180, 34, "data", 17); d.text(230, 122, "token ids  (B, T)")
d.rect(390, 100, 180, 34, "data", 17); d.text(480, 122, "positions 0 … T−1")
d.path("M230,134 V160"); d.path("M480,134 V160")
d.rect(120, 162, 220, 54, "emb"); d.text(230, 185, "Token embedding  wte", "b"); d.text(230, 204, "table  V × C", "m")
d.rect(370, 162, 220, 54, "pos"); d.text(480, 185, "Position embedding  wpe", "b"); d.text(480, 204, "table  T × C  (learned)", "m")
d.path("M230,216 V255 H340"); d.path("M480,216 V255 H370")
d.text(372, 290, "x₀ = wte[ids] + wpe[positions]   (B, T, C)", "m", "start")

# residual stream + block
d.rect(70, 310, 660, 340, "frame", 12)
d.text(90, 334, "Transformer block", "b", "start"); d.text(232, 334, "× n_layer", "s", "start")
d.path("M355,268 V668", "res")
d.plus(355, 255)
d.text(345, 362, "residual stream", "s", "end")
# branch 1: attention
d.add('<circle cx="355" cy="378" r="4" fill="#52514e"/>')
d.path("M355,378 H470"); d.rect(472, 363, 180, 30, "ln"); d.text(562, 383, "LayerNorm  ln_1")
d.path("M562,393 V411")
d.rect(452, 413, 220, 54, "att"); d.text(562, 436, "Multi-head causal", "b"); d.text(562, 455, "self-attention  (figure 2)", "b")
d.path("M562,467 V492 H370"); d.plus(355, 492)
d.text(90, 440, "x = x + attn(ln_1(x))", "mb", "start")
# branch 2: MLP
d.add('<circle cx="355" cy="527" r="4" fill="#52514e"/>')
d.path("M355,527 H470"); d.rect(472, 512, 180, 30, "ln"); d.text(562, 532, "LayerNorm  ln_2")
d.path("M562,542 V560")
d.rect(452, 562, 220, 54, "mlp"); d.text(562, 585, "MLP", "b"); d.text(562, 604, "C → 4C → GELU → C", "m")
d.path("M562,616 V628 H370"); d.plus(355, 628)
d.text(90, 590, "x = x + mlp(ln_2(x))", "mb", "start")

# output
d.path("M355,668 V690")
d.rect(265, 692, 180, 32, "ln"); d.text(355, 713, "LayerNorm  ln_f")
d.path("M355,724 V748")
d.rect(215, 750, 280, 54, "out"); d.text(355, 773, "Output head  lm_head", "b"); d.text(355, 792, "Linear C → V,  weight = wte", "m")
d.text(510, 775, "scores every vocabulary token", "s", "start"); d.text(510, 791, "at every position", "s", "start")
d.path("M355,804 V828")
d.rect(265, 830, 180, 30, "data", 15); d.text(355, 850, "logits  (B, T, V)")
d.path("M355,860 V880")
d.text(355, 900, "softmax → p(next token) at each position  (figure 3)", "", "middle")
# weight tying
d.path("M120,189 H52 V777 H213", "at")
d.add('<text x="40" y="480" text-anchor="middle" class="tie" transform="rotate(-90 40 480)">'
      'same V × C matrix used in and out (weight tying)</text>')
d.save("architecture_overview.svg")

# ---------------------------------------------------------------------------------------------------------
# 2. Multi-head attention
# ---------------------------------------------------------------------------------------------------------
d = SVG(880, 990, "Multi-head causal self-attention")
d.text(40, 38, "Multi-head causal self-attention (gpt/model/attention.py)", "t", "start")
d.text(40, 60, "nh heads of size hd = C / nh, computed in parallel as one batched matmul.", "s", "start")
d.text(40, 76, "tiny: nh = 6, hd = 64    ·    GPT-2 small: nh = 12, hd = 64", "s", "start")
SX = 712  # shape column
d.text(SX, 108, "tensor shape", "s b", "start")

d.rect(330, 96, 220, 34, "data", 17); d.text(440, 118, "x  (from ln_1)"); d.text(SX, 128, "(B, T, C)", "m", "start")
d.path("M440,130 V152")
d.rect(290, 154, 300, 52, "att"); d.text(440, 176, "c_attn: Linear C → 3C", "b"); d.text(440, 194, "Q, K and V from one matmul", "s")
d.text(SX, 185, "(B, T, 3C)", "m", "start")
d.path("M440,206 V222 H260 V240"); d.path("M440,206 V240"); d.path("M440,222 H620 V240")
for cx, name in ((260, "Q  (queries)"), (440, "K  (keys)"), (620, "V  (values)")):
    d.rect(cx - 70, 242, 140, 34, "attl"); d.text(cx, 264, name, "b")
d.text(SX, 264, "(B, T, C) each", "m", "start")
# head stacks
for cx, name in ((260, "q"), (440, "k"), (620, "v")):
    d.path(f"M{cx},276 V296")
    x0 = cx - 55
    for off in (16, 8, 0):
        d.rect(x0 + off, 314 - off, 110, 30, "attl", 6)
    d.text(cx, 334, f"{name}: nh heads", "s")
d.text(40, 318, "split C = nh × hd", "s", "start"); d.text(40, 334, "(view + transpose)", "s", "start")
d.text(SX, 334, "(B, nh, T, hd)", "m", "start")
# scores
d.path("M260,344 V382 H300"); d.path("M440,344 V382 H400")
d.rect(220, 384, 260, 52, "att"); d.text(350, 406, "scores = q · kᵀ / √hd", "b"); d.text(350, 424, "how well each query matches each key", "s")
d.text(SX, 414, "(B, nh, T, T)", "m", "start")
# causal mask
d.path("M350,436 V462")
d.rect(220, 464, 260, 160, "data")
d.text(350, 486, "causal mask", "b"); d.text(350, 503, "key j →", "s")
gx, gy, cs = 306, 510, 22
for i in range(4):
    for j in range(4):
        x, y = gx + j * cs, gy + i * cs
        if j <= i:
            d.add(f'<rect x="{x}" y="{y}" width="{cs}" height="{cs}" fill="#fdeee6" stroke="#eb6834" stroke-width="0.8"/>')
        else:
            d.add(f'<rect x="{x}" y="{y}" width="{cs}" height="{cs}" fill="#f3f2ef" stroke="#c3c2b7" stroke-width="0.8"/>')
            d.text(x + cs / 2, y + 15, "−∞", "", "middle", ' style="font-size:10px;fill:#898781"')
d.text(298, 558, "query i ↓", "s", "end")
d.text(350, 614, "future keys (j > i) are set to −∞", "s")
d.text(40, 540, "position i can only", "s", "start"); d.text(40, 556, "look at tokens 0 … i", "s", "start")
# softmax
d.path("M350,624 V650")
d.rect(220, 652, 260, 52, "att"); d.text(350, 674, "softmax over j", "b"); d.text(350, 692, "each row sums to 1  (+ dropout)", "s")
d.text(SX, 682, "(B, nh, T, T)", "m", "start")
d.text(40, 674, "−∞ → weight 0:", "s", "start"); d.text(40, 690, "the future gets no attention", "s", "start")
# weighted sum
d.path("M350,704 V730")
d.path("M620,344 V757 H602")
d.rect(300, 732, 300, 52, "att"); d.text(450, 754, "weights @ v", "b"); d.text(450, 772, "weighted mix of the visible tokens' values", "s")
d.text(SX, 762, "(B, nh, T, hd)", "m", "start")
# merge + project
d.path("M450,784 V808")
d.rect(300, 810, 300, 40, "data"); d.text(450, 835, "merge heads (transpose + reshape)")
d.text(SX, 835, "(B, T, C)", "m", "start")
d.path("M450,850 V872")
d.rect(300, 874, 300, 52, "att"); d.text(450, 896, "c_proj: Linear C → C", "b"); d.text(450, 914, "combine the heads  (+ dropout)", "s")
d.text(SX, 904, "(B, T, C)", "m", "start")
d.path("M450,926 V950")
d.text(450, 970, "back to the residual stream:  x = x + attn(ln_1(x))", "", "middle")
d.save("attention.svg")

# ---------------------------------------------------------------------------------------------------------
# 3. Input and output layers
# ---------------------------------------------------------------------------------------------------------
d = SVG(1040, 700, "Input and output layers: token ids to embeddings and back")
d.text(40, 38, "Input and output layers: token ids → vectors → next-token probabilities", "t", "start")
d.text(40, 60, "A real example from the trained tiny model (C = 384). Each vector is drawn as its first 8 of 384 numbers.", "s", "start")

BLUE = [0.85, 0.25, 0.55, 0.15, 0.7, 0.35, 0.9, 0.45]
GREEN = [0.3, 0.75, 0.2, 0.6, 0.45, 0.85, 0.25, 0.5]
GRAY = [0.6, 0.4, 0.7, 0.25, 0.65, 0.5, 0.8, 0.35]


def strip(cx, y, color, pattern, shift):
    for k in range(8):
        a = pattern[(k + shift) % 8]
        d.add(f'<rect x="{cx - 64 + k * 16}" y="{y}" width="15" height="16" rx="2" fill="{color}" fill-opacity="{a:.2f}"/>')


d.text(40, 100, "Input", "b", "start")
d.rect(40, 118, 180, 34, "data", 6); d.text(130, 140, "“Once upon a time”")
d.path("M220,135 H246")
d.rect(248, 118, 140, 34, "ln", 6); d.text(318, 140, "GPT-2 BPE tokenizer", "s")
COLS = [470, 620, 770, 920]
TOKS = [("Once", 7454), ("␣upon", 2402), ("␣a", 257), ("␣time", 640)]
d.path("M388,135 H408")
for t, (cx, (tok, tid)) in enumerate(zip(COLS, TOKS)):
    d.rect(cx - 60, 118, 120, 34, "data", 17)
    d.add(f'<text x="{cx}" y="140" text-anchor="middle"><tspan class="b">{escape(tok)}</tspan>'
          f'<tspan class="m" dx="6">{tid}</tspan></text>')
    d.path(f"M{cx},152 V176")
    d.text(cx, 190, f"wte[{tid}]", "m"); strip(cx, 196, "#2a78d6", BLUE, t * 3)
    d.text(cx, 237, "+", "b")
    d.text(cx, 256, f"wpe[{t}]", "m"); strip(cx, 262, "#1baf7a", GREEN, t * 5)
    d.text(cx, 303, "=", "b")
    strip(cx, 312, "#52514e", GRAY, t * 2); d.text(cx, 346, f"x₀ at position {t}", "m")
d.text(40, 202, "Token embedding", "b", "start"); d.text(40, 219, "row  id  of wte  (50,257 × 384)", "s", "start")
d.text(40, 268, "Position embedding", "b", "start"); d.text(40, 285, "row  t  of wpe  (256 × 384)", "s", "start")
d.text(40, 318, "Input to block 1", "b", "start"); d.text(40, 335, "x₀: (B = 1, T = 4, C = 384)", "s", "start")

# divider
d.add('<path d="M40,380 H1000" stroke="#e1e0d9" stroke-width="1"/>')
d.text(40, 414, "Output", "b", "start")
d.text(98, 414, "(every position predicts the token after it; the last one gives the next token to generate)", "s", "start")

d.rect(40, 440, 180, 70, "data"); d.text(130, 464, "hidden state h", "b"); d.text(130, 482, "last position, after ln_f", "s")
d.text(130, 498, "(384)", "m")
d.path("M220,475 H246")
d.rect(248, 440, 240, 70, "out"); d.text(368, 463, "lm_head:  logits = h · wteᵀ", "b")
d.text(368, 481, "score of token v = h · wte[v]", "s"); d.text(368, 497, "(384 → 50,257)", "m")
d.path("M488,475 H514")
d.rect(516, 440, 170, 70, "data"); d.text(601, 463, "logits", "b"); d.text(601, 481, "one score per token", "s")
d.text(601, 497, "“,” = 15.97 (highest)", "m")
d.path("M686,475 H712")
d.rect(714, 455, 96, 40, "ln"); d.text(762, 480, "softmax")
d.path("M810,475 H836")
PROBS = [("“,”", 0.934), ("“␣there”", 0.064), ("“␣in”", 0.001), ("“␣a”", 0.000)]
d.text(838, 440, "p(next token)", "s b", "start")
for k, (tok, p) in enumerate(PROBS):
    y = 452 + k * 18
    d.text(900, y + 11, tok, "m", "end")
    d.add(f'<rect x="906" y="{y + 1}" width="{max(1.5, p * 80):.1f}" height="12" rx="2" fill="#6250d6"/>')
    d.text(910 + max(1.5, p * 80), y + 11, f"{p:.3f}", "m", "start")
d.path("M920,526 V556")
d.rect(560, 558, 440, 56, "data"); d.text(780, 580, "pick “,” (id 11)", "b")
d.text(780, 598, "greedy = most likely, or sample  →  decode: “Once upon a time,”", "s")
d.text(560, 640, "…then append it and run the model again for the next token.", "s", "start")

# weight tying
d.path("M368,438 V204 H400", "at")
d.add('<text x="384" y="335" text-anchor="middle" class="tie" transform="rotate(-90 384 335)">same matrix (tied)</text>')
d.text(40, 580, "lm_head reuses the token-embedding table:", "s", "start")
d.text(40, 596, "a token's input vector is also the direction", "s", "start")
d.text(40, 612, "the model scores it with at the output.", "s", "start")
d.save("input_output.svg")
print("wrote", *sorted(p.name for p in OUT.glob("*.svg")))
