"""Draw the eight architecture diagrams used in the README, as plain (hand-editable) SVG files.

    artifacts/architecture_overview.svg   the whole model: embeddings -> N blocks on the residual stream -> output head
    artifacts/transformer_block.svg       one block: ln_1 -> attention -> add, ln_2 -> MLP -> add
    artifacts/attention.svg               multi-head causal self-attention, step by step with tensor shapes
    artifacts/causal_mask.svg             the causal mask on one real head: scores -> future set to -inf -> softmax (--ckpt)
    artifacts/embed_input.svg             input: token ids -> embeddings (one-hot x wte, then a worked example)
    artifacts/embed_output.svg            output: embeddings -> token ids (h x wte^T, then a worked example)
    artifacts/position_similarity.svg     how similar position vectors are: before vs. after training (--ckpt), sinusoidal for reference
    artifacts/attention_by_layer.svg      how far back each layer attends: distribution of per-prediction reach (--ckpt, data/)
    artifacts/word_importance.svg         p(correct next word) when one earlier word is replaced, row by row (--ckpt)
    artifacts/teacher_forcing.svg         teacher-forced vs. free-running: where each input word comes from (--ckpt)
    artifacts/tiny_vs_gpt2.svg            the same story, teacher-forced, through tiny and OpenAI's GPT-2 (--ckpt, HF)

Usage: python scripts/draw_diagrams.py [--out artifacts]
Dimensions are shown as symbols (B, T, C, N, nh, hd, V). The worked examples in embed_input.svg and embed_output.svg
(token ids, probabilities) come from the trained tiny model.
"""

import argparse
from html import escape
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "artifacts"))
parser.add_argument("--ckpt", default=str(Path(__file__).resolve().parents[1] / "out" / "tiny" / "ckpt.pt"),
                    help="trained checkpoint whose learned position embeddings figure 6 shows")
ARGS = parser.parse_args()
OUT = Path(ARGS.out)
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
  .blk { fill: #f6f5f2; stroke: #52514e; stroke-width: 1.5; }
  .a { stroke: #52514e; stroke-width: 1.5; fill: none; marker-end: url(#ah); }
  .at { stroke: #6250d6; stroke-width: 1.5; fill: none; stroke-dasharray: 5 4; marker-end: url(#aht); }
  .res { stroke: #c3c2b7; stroke-width: 6; fill: none; stroke-linecap: round; }
</style>
<defs>
  <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker>
  <marker id="aht" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#6250d6"/></marker>
  <marker id="aho" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#eb6834"/></marker>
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
# 1. Overview: the stack of blocks on the residual stream
# ---------------------------------------------------------------------------------------------------------
d = SVG(780, 900, "GPT-2 architecture overview")
d.text(40, 38, "GPT-2 architecture (the GPT class in gpt/model/)", "t", "start")
d.text(40, 60, "B batch · T sequence length · C width (n_embd) · N blocks (n_layer) · V vocabulary size", "s", "start")

SX = 300  # x of the residual stream
d.rect(210, 98, 180, 34, "data", 17); d.text(SX, 120, "token ids  (B, T)")
d.path(f"M{SX},132 V158")
d.rect(180, 160, 240, 54, "emb"); d.text(SX, 183, "Embeddings", "b")
d.text(SX, 202, "token wte[id] + position wpe[t]", "s")
d.path(f"M{SX},214 V598", "res")
d.text(SX - 10, 246, "residual stream", "s", "end"); d.text(SX - 10, 262, "(B, T, C)", "m", "end")

BLOCKS = [(1, 290), (2, 390), ("N", 540)]  # (label, y of the branch-off point)
for label, y in BLOCKS:
    d.add(f'<circle cx="{SX}" cy="{y}" r="4" fill="#52514e"/>')
    d.path(f"M{SX},{y} H428")
    d.rect(430, y - 24, 180, 48, "blk"); d.text(520, y - 3, f"Block {label}", "b")
    d.text(520, y + 14, "attention + MLP  (fig. 2)", "s")
    d.path(f"M520,{y + 24} V{y + 48} H{SX + 14}"); d.plus(SX, y + 48)
    d.add(f'<text x="{SX - 22}" y="{y + 52}" text-anchor="end" class="mb">x = x + Δ'
          f'<tspan baseline-shift="sub" style="font-size:10px">{label}</tspan>(x)</text>')
d.text(520, 480, "⋮", "b"); d.text(SX - 22, 484, "⋮", "b", "end")
d.text(625, 536, "N = n_layer", "s", "start")

d.path(f"M{SX},598 V612")
d.rect(210, 614, 180, 32, "ln"); d.text(SX, 635, "LayerNorm  ln_f")
d.path(f"M{SX},646 V670")
d.rect(170, 672, 260, 54, "out"); d.text(SX, 695, "Output head  lm_head", "b")
d.text(SX, 714, "logits = h · wteᵀ  (the same wte)", "s")
d.path(f"M{SX},726 V748")
d.rect(215, 750, 170, 30, "data", 15); d.text(SX, 770, "logits  (B, T, V)")
d.path(f"M{SX},780 V800")
d.text(SX, 820, "softmax → p(next token) at each position", "", "middle")
# weight tying
d.path("M180,187 H60 V699 H168", "at")
d.add('<text x="48" y="443" text-anchor="middle" class="tie" transform="rotate(-90 48 443)">'
      'shared: one V × C matrix wte, used at the input and the output</text>')
d.text(40, 856, "Each block reads the stream and adds its update Δ back; the stream is never overwritten, so every block", "s", "start")
d.text(40, 872, "(and the output head) sees the embeddings plus the sum of all earlier updates. Figure 2 shows what Δ is.", "s", "start")
d.save("architecture_overview.svg")

# ---------------------------------------------------------------------------------------------------------
# 2. One transformer block
# ---------------------------------------------------------------------------------------------------------
d = SVG(780, 580, "One transformer block")
d.text(40, 38, "One transformer block (Block in gpt/model/gpt.py)", "t", "start")
d.text(40, 60, "Pre-LayerNorm: each sublayer normalizes its input, and its output is added to the residual stream.", "s", "start")

SX = 300
d.rect(130, 82, 340, 34, "data", 17); d.text(SX, 104, "x  from the previous block (or the embeddings)")
d.path(f"M{SX},116 V478", "res")
d.text(SX - 10, 140, "residual stream  (B, T, C)", "s", "end")
# attention sublayer
d.add(f'<circle cx="{SX}" cy="160" r="4" fill="#52514e"/>')
d.path(f"M{SX},160 H418"); d.rect(420, 145, 160, 30, "ln"); d.text(500, 165, "LayerNorm  ln_1")
d.path("M500,175 V193")
d.rect(390, 195, 220, 54, "att"); d.text(500, 218, "Multi-head causal", "b"); d.text(500, 237, "self-attention  (fig. 3)", "b")
d.text(622, 218, "tokens exchange", "s", "start"); d.text(622, 234, "information", "s", "start")
d.path(f"M500,249 V276 H{SX + 14}"); d.plus(SX, 276)
d.text(SX - 22, 280, "x = x + attn(ln_1(x))", "mb", "end")
# MLP sublayer
d.add(f'<circle cx="{SX}" cy="312" r="4" fill="#52514e"/>')
d.path(f"M{SX},312 H418"); d.rect(420, 297, 160, 30, "ln"); d.text(500, 317, "LayerNorm  ln_2")
d.path("M500,327 V345")
d.rect(390, 347, 220, 54, "mlp"); d.text(500, 370, "MLP", "b"); d.text(500, 389, "C → 4C → GELU → C", "m")
d.text(622, 370, "each token is", "s", "start"); d.text(622, 386, "processed on its own", "s", "start")
d.path(f"M500,401 V428 H{SX + 14}"); d.plus(SX, 428)
d.text(SX - 22, 432, "x = x + mlp(ln_2(x))", "mb", "end")
d.path(f"M{SX},478 V490")
d.rect(130, 492, 340, 34, "data", 17); d.text(SX, 514, "x  to the next block (or ln_f)")
d.text(40, 556, "Together the two additions are this block's update in figure 1:  Δ(x) = attn(…) + mlp(…), and the block outputs x + Δ(x).", "s", "start")
d.save("transformer_block.svg")

# ---------------------------------------------------------------------------------------------------------
# 3. Multi-head attention
# ---------------------------------------------------------------------------------------------------------
d = SVG(880, 990, "Multi-head causal self-attention")
d.text(40, 38, "Multi-head causal self-attention (gpt/model/attention.py)", "t", "start")
d.text(40, 60, "nh heads of size hd = C / nh, computed in parallel as one batched matmul.", "s", "start")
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
for cx, name in ((260, "Q"), (440, "K"), (620, "V")):
    d.path(f"M{cx},276 V296")
    x0 = cx - 55
    for off in (16, 8, 0):
        d.rect(x0 + off, 314 - off, 110, 30, "attl", 6)
    d.text(cx, 334, f"{name}: nh heads", "s")
d.text(40, 318, "split C = nh × hd", "s", "start"); d.text(40, 334, "(view + transpose)", "s", "start")
d.text(SX, 334, "(B, nh, T, hd)", "m", "start")
# scores
d.path("M260,344 V382"); d.path("M440,344 V382")
d.rect(220, 384, 260, 66, "att")
d.text(336, 418, "scores =", "b", "end")
d.add('<text x="378" y="406" text-anchor="middle" class="b">Q K<tspan baseline-shift="super" style="font-size:10px">T</tspan></text>')
d.add('<path d="M352,412 H404" stroke="#0b0b0b" stroke-width="1.2"/>')  # fraction bar
d.add('<path d="M361,425 L364,432 L369,417 H392" fill="none" stroke="#0b0b0b" stroke-width="1.2"/>')  # square root
d.text(380, 430, "hd", "b")
d.text(350, 444, "how well each query matches each key", "s")
d.text(SX, 414, "(B, nh, T, T)", "m", "start")
# causal mask
d.path("M350,450 V462")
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
d.rect(300, 732, 300, 52, "att"); d.text(450, 754, "weights · V", "b"); d.text(450, 772, "weighted mix of the visible tokens' values", "s")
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
# 5. Input: token ids -> embeddings      6. Output: embeddings -> token ids
#    each: the idea as a matrix product (top), then a worked example from the trained tiny model (bottom)
# ---------------------------------------------------------------------------------------------------------
CS = 14  # matrix cell size
LIGHT, BLUE, VIOLET = "#e8f1fc", "#2a78d6", "#6250d6"
ROW_PATTERN = [0.9, 0.35, 0.7, 0.2, 0.8, 0.5]  # the highlighted token's C numbers (as shades)
STRIP_BLUE = [0.85, 0.25, 0.55, 0.15, 0.7, 0.35, 0.9, 0.45]
STRIP_GREEN = [0.3, 0.75, 0.2, 0.6, 0.45, 0.85, 0.25, 0.5]
STRIP_GRAY = [0.6, 0.4, 0.7, 0.25, 0.65, 0.5, 0.8, 0.35]


def cell(x, y, fill, opacity=1.0, stroke="#ffffff"):
    d.add(f'<rect x="{x}" y="{y}" width="{CS}" height="{CS}" fill="{fill}" fill-opacity="{opacity:.2f}" '
          f'stroke="{stroke}" stroke-width="1"/>')


def strip(cx, y, color, pattern, shift):  # a vector drawn as its first 8 numbers
    for k in range(8):
        a = pattern[(k + shift) % 8]
        d.add(f'<rect x="{cx - 64 + k * 16}" y="{y}" width="15" height="16" rx="2" fill="{color}" fill-opacity="{a:.2f}"/>')


def shifted(dy):  # draw the next part dy pixels lower
    d.add(f'<g transform="translate(0,{dy})">')


# ---- figure 5: input
d = SVG(1040, 700, "Input: token ids to embeddings")
d.text(40, 38, "Input: token ids → embeddings", "t", "start")
d.text(40, 60, "wte is a V × C matrix whose row v is the vector of token v (the same matrix the output uses, figure 6);", "s", "start")
d.text(40, 76, "wpe is a T × C matrix with one row per position.", "s", "start")

d.text(40, 112, "The idea: a lookup is a one-hot vector times wte", "b", "start")
shifted(28)  # leave room under the heading for the matrix label
ID, Y0 = 5, 200  # index of the token's 1 in the one-hot vector; y of its row
for k in range(14):
    x = 80 + k * CS
    cell(x, Y0, BLUE if k == ID else "#f3f2ef", 1.0, "#c3c2b7")
    d.text(x + CS / 2, Y0 + 11, "1" if k == ID else "0", "", "middle",
           ' style="font-size:9px;fill:' + ("#ffffff" if k == ID else "#898781") + '"')
d.text(80 + ID * CS + CS / 2, Y0 - 8, "id", "m")
d.text(178, Y0 + 34, "one-hot(id)", "s"); d.text(178, Y0 + 50, "(1 × V)", "m")
d.text(298, Y0 + 12, "×", "b")
MX, MY = 320, Y0 - ID * CS  # wte drawn so that row ID lines up with the one-hot vector
for r in range(14):
    for c in range(6):
        cell(MX + c * CS, MY + r * CS, BLUE, ROW_PATTERN[c] if r == ID else 0.12)
d.text(MX + 42, MY - 10, "wte", "b"); d.text(MX + 42, MY + 14 * CS + 18, "(V × C)", "m")
d.text(426, Y0 + 12, "=", "b")
for c in range(6):
    cell(448 + c * CS, Y0, BLUE, ROW_PATTERN[c])
d.text(490, Y0 + 34, "wte[id]", "m"); d.text(490, Y0 + 50, "(1 × C)", "m")
d.text(580, 192, "A one-hot vector times wte picks out row id,", "s", "start")
d.text(580, 208, "so an embedding is just a lookup.", "s", "start")
d.text(580, 230, "code: self.wte(idx) = wte[idx]", "m", "start")
d.add("</g>")

d.add('<path d="M40,400 H1000" stroke="#e1e0d9" stroke-width="1"/>')
shifted(324)
d.text(40, 100, "Example from the trained tiny model", "b", "start")
d.text(322, 100, "(each vector has C numbers; only the first 8 are drawn)", "s", "start")
d.rect(40, 118, 180, 34, "data", 6); d.text(130, 140, "“Once upon a time”")
d.path("M220,135 H246")
d.rect(248, 118, 140, 34, "ln", 6); d.text(318, 140, "GPT-2 BPE tokenizer", "s")
COLS = [470, 620, 770, 920]
TOKS = [("Once", 7454), ("␣upon", 2402), ("␣a", 257), ("␣time", 640)]
d.path("M388,135 H408")
for t, (cx, (tk, tid)) in enumerate(zip(COLS, TOKS)):
    d.rect(cx - 60, 118, 120, 34, "data", 17)
    d.add(f'<text x="{cx}" y="140" text-anchor="middle"><tspan class="b">{escape(tk)}</tspan>'
          f'<tspan class="m" dx="6">{tid}</tspan></text>')
    d.path(f"M{cx},152 V176")
    d.text(cx, 190, f"wte[{tid}]", "m"); strip(cx, 196, "#2a78d6", STRIP_BLUE, t * 3)
    d.text(cx, 237, "+", "b")
    d.text(cx, 256, f"wpe[{t}]", "m"); strip(cx, 262, "#1baf7a", STRIP_GREEN, t * 5)
    d.text(cx, 303, "=", "b")
    strip(cx, 312, "#52514e", STRIP_GRAY, t * 2); d.text(cx, 346, f"x₀ at position {t}", "m")
d.text(40, 202, "Token embedding", "b", "start"); d.text(40, 219, "row  id  of wte  (V × C)", "s", "start")
d.text(40, 268, "Position embedding", "b", "start"); d.text(40, 285, "row  t  of wpe  (T × C)", "s", "start")
d.text(40, 318, "Input to block 1", "b", "start"); d.text(40, 335, "x₀: (B, T, C)", "s", "start")
d.add("</g>")
d.save("embed_input.svg")

# ---- figure 6: output
d = SVG(1040, 630, "Output: embeddings to token ids")
d.text(40, 38, "Output: embeddings → token ids", "t", "start")
d.text(40, 60, "The final vector h at a position is scored against every row of wte, the same matrix as the input (figure 5);", "s", "start")
d.text(40, 76, "softmax turns the V scores into probabilities for the next token.", "s", "start")

shifted(-300)  # this part was laid out 300 px lower
d.text(40, 412, "The idea: h times wteᵀ scores every token", "b", "start")
WIN, Y1 = 9, 520  # column of the winning token; y of the row vectors
H_PATTERN = [0.8, 0.3, 0.75, 0.25, 0.85, 0.45]
for c in range(6):
    cell(80 + c * CS, Y1, "#52514e", H_PATTERN[c])
d.text(122, Y1 + 34, "h", "m"); d.text(122, Y1 + 50, "(1 × C)", "m")
d.text(196, Y1 + 12, "×", "b")
TX, TY = 218, Y1 - 3 * CS  # wte transposed: C rows x V columns
for r in range(6):
    for c in range(14):
        cell(TX + c * CS, TY + r * CS, BLUE, ROW_PATTERN[r] if c == WIN else 0.12)
d.text(TX + 98, TY - 10, "wteᵀ", "b"); d.text(TX + 98, TY + 6 * CS + 18, "(C × V)", "m")
d.text(TX + WIN * CS + CS / 2, TY + 6 * CS + 34, "column v = row v of wte", "s")
d.text(434, Y1 + 12, "=", "b")
LOGITS = [0.15, 0.3, 0.1, 0.45, 0.2, 0.55, 0.1, 0.35, 0.25, 1.0, 0.2, 0.4, 0.15, 0.3]
for k in range(14):
    cell(456 + k * CS, Y1, VIOLET, LOGITS[k])
d.text(456 + WIN * CS + CS / 2, Y1 - 8, "max", "s")
d.text(554, Y1 + 34, "logits", "m"); d.text(554, Y1 + 50, "(1 × V)", "m")
d.text(720, 500, "logit[v] = h · wte[v]: the token whose", "s", "start")
d.text(720, 516, "vector h points along scores highest.", "s", "start")
d.add("</g>")

d.add('<path d="M40,346 H1000" stroke="#e1e0d9" stroke-width="1"/>')
shifted(-30)
d.text(40, 414, "Example from the trained tiny model", "b", "start")
d.text(322, 414, "(every position predicts the token after it; the last one gives the next token)", "s", "start")
d.rect(40, 440, 180, 70, "data"); d.text(130, 464, "hidden state h", "b"); d.text(130, 482, "last position, after ln_f", "s")
d.text(130, 498, "(C)", "m")
d.path("M220,475 H246")
d.rect(248, 440, 240, 70, "out"); d.text(368, 463, "lm_head:  logits = h · wteᵀ", "b")
d.text(368, 481, "score of token v = h · wte[v]", "s"); d.text(368, 497, "(C → V)", "m")
d.path("M488,475 H514")
d.rect(516, 440, 170, 70, "data"); d.text(601, 468, "logits", "b"); d.text(601, 488, "one score per token  (V)", "s")
d.path("M686,475 H712")
d.rect(714, 455, 96, 40, "ln"); d.text(762, 480, "softmax")
d.path("M810,475 H836")
PROBS = [("“,”", 0.934), ("“␣there”", 0.064), ("“␣in”", 0.001), ("“␣a”", 0.000)]
d.text(838, 440, "p(next token)", "s b", "start")
for k, (tk, pr) in enumerate(PROBS):
    y = 452 + k * 18
    d.text(900, y + 11, tk, "m", "end")
    d.add(f'<rect x="906" y="{y + 1}" width="{max(1.5, pr * 80):.1f}" height="12" rx="2" fill="#6250d6"/>')
    d.text(910 + max(1.5, pr * 80), y + 11, f"{pr:.3f}", "m", "start")
d.path("M920,526 V556")
d.rect(560, 558, 440, 56, "data"); d.text(780, 580, "pick “,”", "b")
d.text(780, 598, "greedy = most likely, or sample  →  decode: “Once upon a time,”", "s")
d.text(560, 640, "…then append it and run the model again for the next token.", "s", "start")
d.add("</g>")
d.save("embed_output.svg")


# ---------------------------------------------------------------------------------------------------------
# 6. Position embeddings: similarity of wpe[i] and wpe[j] (needs a trained checkpoint)
# ---------------------------------------------------------------------------------------------------------
def position_similarity_figure(ckpt_path: Path):
    import base64
    import io
    import sys

    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.model.embeddings import sinusoidal_table

    learned = torch.load(ckpt_path, map_location="cpu")["model"]["wpe.weight"].float()
    T, C = learned.shape

    def cosine(t):
        n = torch.nn.functional.normalize(t, dim=1)
        return (n @ n.T).numpy()

    neutral, pos, neg = np.array([240, 239, 236.]), np.array([16, 66, 129.]), np.array([208, 59, 59.])

    def heatmap_uri(sim):  # diverging: blue = similar, gray = unrelated, red = opposite
        v = sim[..., None]
        rgb = np.where(v >= 0, neutral + v * (pos - neutral), neutral + (-v) * (neg - neutral))
        buf = io.BytesIO()
        Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(buf, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    from gpt.model.config import GPTConfig
    from gpt.model.embeddings import PositionalEmbedding

    torch.manual_seed(0)  # a freshly initialized table, as at the start of training
    initial = PositionalEmbedding(GPTConfig(seq_len=T, n_embd=C)).weight.detach()
    panels = [("before training (random)", cosine(initial)),
              ("after training (learned)", cosine(learned)),
              ("sinusoidal (reference)", cosine(sinusoidal_table(T, C)))]

    SIZE, GAP, X0 = 200, 52, 70
    d = SVG(X0 + 3 * SIZE + 2 * GAP + 80, 420, "Similarity between position vectors")
    d.text(40, 38, "Position embeddings: how similar is position i to position j?", "t", "start")
    d.text(40, 60, "Cosine similarity of wpe[i] and wpe[j], for i, j = 0 … T−1, before and after training.", "s", "start")
    for p, (title, sim) in enumerate(panels):
        x0, y0 = X0 + p * (SIZE + GAP), 104
        d.text(x0 + SIZE / 2, y0 - 12, title, "b")
        d.add(f'<image x="{x0}" y="{y0}" width="{SIZE}" height="{SIZE}" href="{heatmap_uri(sim)}" '
              'style="image-rendering:pixelated"/>')
        d.add(f'<rect x="{x0}" y="{y0}" width="{SIZE}" height="{SIZE}" fill="none" stroke="#c3c2b7"/>')
        d.text(x0 - 6, y0 + 12, "0", "m", "end"); d.text(x0 - 6, y0 + SIZE, "T−1", "m", "end")
        d.text(x0 - 10, y0 + SIZE / 2 + 4, "i", "mb", "end")
        d.text(x0, y0 + SIZE + 16, "0", "m", "start"); d.text(x0 + SIZE, y0 + SIZE + 16, "T−1", "m", "end")
        d.text(x0 + SIZE / 2, y0 + SIZE + 18, "j", "mb")
        at = lambda k: float(np.diagonal(sim, k).mean())
        d.text(x0, y0 + SIZE + 40, "average similarity at distance", "s", "start")
        fmt = lambda v: "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
        d.text(x0, y0 + SIZE + 56, f"1: {fmt(at(1))} · 50: {fmt(at(50))} · 200: {fmt(at(200))}", "m", "start")
    # color bar
    cx = X0 + 3 * SIZE + 2 * GAP + 18
    d.add('<defs><linearGradient id="cbar" x1="0" y1="0" x2="0" y2="1">'
          '<stop offset="0" stop-color="#104281"/><stop offset="0.5" stop-color="#f0efec"/>'
          '<stop offset="1" stop-color="#d03b3b"/></linearGradient></defs>')
    d.add(f'<rect x="{cx}" y="104" width="14" height="{SIZE}" fill="url(#cbar)" stroke="#c3c2b7"/>')
    for frac, label in ((0, "1"), (0.5, "0"), (1, "−1")):
        d.text(cx + 20, 104 + frac * SIZE + 4, label, "m", "start")
    d.text(40, 392, "Blue: similar · gray: unrelated · red: opposite. Before training all positions are unrelated; after training, neighboring", "s", "start")
    d.text(40, 408, "positions are similar and distant ones opposite, so the model learned that positions are ordered.", "s", "start")
    d.save("position_similarity.svg")


# ---------------------------------------------------------------------------------------------------------
# 7. How far back each layer attends: distribution of the predicting token's reach (needs ckpt + val data)
# ---------------------------------------------------------------------------------------------------------
HISTORY = 128  # every prediction measured has at least this many tokens before it
COVER = 0.9  # reach = tokens back needed to cover this share of a prediction's attention


def attention_by_layer_figure(ckpt_path: Path, data_dir: Path, n_windows: int = 64):
    import math
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.data import TokenLoader
    from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint

    model = model_from_checkpoint(load_checkpoint(ckpt_path)).eval()
    T = model.config.seq_len
    reach = [[] for _ in model.blocks]
    share = [[] for _ in model.blocks]  # reach / tokens available to that prediction

    def forward_keeping_weights(self, x):  # same math as CausalSelfAttention.forward, plus the measurement
        B, T_, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T_, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = F.softmax(att.masked_fill(~self.mask[:, :, :T_, :T_], float("-inf")), dim=-1)
        rows = att.mean(dim=1)[:, HISTORY:, :]  # predicting tokens at positions HISTORY..T-1, averaged over heads
        query = torch.arange(HISTORY, T_)[:, None]
        keys = query - torch.arange(T_)[None, :]  # key position d tokens back, d = 0..T-1
        back = torch.gather(rows, 2, keys.clamp(min=0).expand(B, -1, -1)) * (keys >= 0)
        covered = back.cumsum(dim=-1) >= COVER  # within the last d + 1 tokens
        r = covered.float().argmax(dim=-1) + 1  # (B, number of predicting tokens)
        reach[self.layer_index] += r.flatten().tolist()
        share[self.layer_index] += (r / (query.T + 1)).flatten().tolist()  # position i has i + 1 tokens up to itself
        return self.c_proj((att @ v).transpose(1, 2).contiguous().view(B, T_, C))

    for i, blk in enumerate(model.blocks):
        blk.attn.layer_index = i
        blk.attn.forward = forward_keeping_weights.__get__(blk.attn)
    torch.manual_seed(0)
    loader = TokenLoader(data_dir / "val.bin", 16, T, "cpu")
    with torch.no_grad():
        for _ in range(n_windows // 16):
            model(loader.get_batch()[0])

    def pct(r, p):
        r = sorted(r)
        return r[int(p * (len(r) - 1))]

    n = len(reach[0])
    L, R, TOP, ROW, BAR = 110, 590, 112, 80, 40
    BIN = 4  # tokens per histogram bin
    X = lambda k: L + k / T * (R - L)
    d = SVG(800, TOP + len(reach) * ROW + 62, "How far back each layer attends")
    d.text(40, 38, "How far back does each layer attend?", "t", "start")
    d.text(40, 60, f"Validation text, {n:,} predictions. For each token predicting the next one: how many tokens back cover {COVER:.0%} of its", "s", "start")
    d.text(40, 76, f"attention (averaged over heads). Context length T = {T}; each prediction here has {HISTORY}–{T - 1} tokens before it.", "s", "start")
    d.text(612, TOP - 12, "median reach", "s b", "start")
    for li, (r, sh) in enumerate(zip(reach, share)):
        y0 = TOP + li * ROW
        counts = [0] * (T // BIN)
        for v in r:
            counts[min((v - 1) // BIN, len(counts) - 1)] += 1
        top = max(counts)
        d.text(40, y0 + BAR - 12, f"layer {li + 1}", "b", "start")
        d.add(f'<path d="M{L},{y0 + BAR} H{R}" stroke="#c3c2b7" stroke-width="1"/>')
        for b, c in enumerate(counts):
            if c:
                h = c / top * BAR
                d.add(f'<rect x="{X(b * BIN) + 0.6:.1f}" y="{y0 + BAR - h:.1f}" width="{X(BIN) - L - 1.2:.1f}" '
                      f'height="{h:.1f}" fill="#2a78d6"/>')
        for k in (0, 64, 128, 192, 256):  # an x-axis under every histogram
            d.add(f'<path d="M{X(k):.1f},{y0 + BAR} v3" stroke="#c3c2b7" stroke-width="1"/>')
            d.text(X(k), y0 + BAR + 14, str(k), "m", "middle", ' style="font-size:10px"')
        med = pct(r, 0.5)
        d.add(f'<path d="M{X(med):.1f},{y0 - 2} V{y0 + BAR}" stroke="#0b0b0b" stroke-width="1.5"/>')
        d.text(612, y0 + BAR - 18, f"{med} tokens", "b", "start")
        d.text(612, y0 + BAR - 2, f"{pct(sh, 0.5):.0%} of its context", "s", "start")
    yb = TOP + len(reach) * ROW
    d.text((L + R) / 2, yb - 10, f"tokens back needed to cover {COVER:.0%} of a prediction's attention (axis spans the full context, 0 to T)", "s")
    d.text(40, yb + 18, "Layer 2 is a fixed-size sliding window: about a dozen tokens, a few percent of the context, for almost every prediction.", "s", "start")
    d.text(40, yb + 34, "Layers 5 and 6 reach as far as the text requires; layer 1 spreads over most of the context.", "s", "start")
    d.save("attention_by_layer.svg")


# ---------------------------------------------------------------------------------------------------------
# 8. Which words matter for the next word: occlusion (needs a checkpoint)
# ---------------------------------------------------------------------------------------------------------
IMPORTANCE_EXAMPLES = [  # (text, correct next word, the earlier words to replace one at a time)
    ("Tom saw a big dog in the park. He smiled and wanted to pet the", " dog", [" pet", " dog", " park", " big"]),
    ("Sam found a shiny key under a tree in the garden. He picked up the", " key", [" picked", " key", " garden", " shiny"]),
]
FILLER = " it"  # the neutral word each earlier word is replaced with


def word_importance_figure(ckpt_path: Path):
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.data import load_tokenizer
    from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint

    model = model_from_checkpoint(load_checkpoint(ckpt_path)).eval()
    tok = load_tokenizer()
    filler = tok.encode(FILLER)[0]

    def predict(ids):  # p(next token) = softmax over the scores h · wte[v] of every token v
        with torch.no_grad():
            return F.softmax(model(torch.tensor([ids]))[0, -1], dim=-1)

    CW, LX, X0, BX, BW = 7.2, 130, 144, 644, 150  # char width at 12px, label column end, sentence x, bar x and width
    ORANGE, BLUE = "#eb6834", "#2a78d6"
    n_rows = sum(1 + len(r[2]) for r in IMPORTANCE_EXAMPLES)
    d = SVG(980, 150 + n_rows * 30 + len(IMPORTANCE_EXAMPLES) * 34 + 40, "What happens when one word is replaced")
    d.text(40, 38, "What happens to the prediction when one earlier word is replaced?", "t", "start")
    d.text(40, 60, "p(correct word) is the model's probability for the correct next word: the softmax over the scores h · wte[v] of all V tokens,", "s", "start")
    d.text(40, 76, f"where h is the model's final vector at the last word. Each perturbed input replaces one earlier word with “{FILLER.strip()}” (orange); the model is then run again.", "s", "start")

    y = 112
    for text, target, replace in IMPORTANCE_EXAMPLES:
        ids, t = tok.encode(text), tok.encode(target)[0]
        toks = [tok.decode([i]) for i in ids]
        d.text(LX, y, "changed", "s b", "end")
        d.text(X0, y, "sentence given to the model", "s b", "start")
        d.text(BX, y, f"p({target.strip()})", "s b", "start")
        d.text(BX + BW + 64, y, "top guess", "s b", "start")
        y += 14
        rows = [(None, ids)] + [(w, ids[:toks.index(w)] + [filler] + ids[toks.index(w) + 1:]) for w in replace]
        for w, row_ids in rows:
            probs = predict(row_ids)
            p_t = probs[t].item()
            x = X0
            for j, i in enumerate(row_ids):
                piece = tok.decode([i]) if j else tok.decode([i]).lstrip(" ")
                lead = len(piece) - len(piece.lstrip(" "))
                word = piece.lstrip(" ")
                if w is not None and j == toks.index(w):  # the replaced word
                    d.add(f'<rect x="{x + lead * CW - 2:.1f}" y="{y + 2}" width="{len(word) * CW + 4:.1f}" height="19" rx="3" fill="{ORANGE}"/>')
                    d.add(f'<text x="{x + lead * CW:.1f}" y="{y + 16}" class="m" style="fill:#ffffff;font-size:12px">{escape(word)}</text>')
                else:
                    d.add(f'<text x="{x + lead * CW:.1f}" y="{y + 16}" class="m" style="fill:#0b0b0b;font-size:12px">{escape(word)}</text>')
                x += len(piece) * CW
            label = "none" if w is None else f"{w.strip()} → {FILLER.strip()}"
            d.text(LX, y + 16, label, "s", "end")
            d.add(f'<rect x="{BX}" y="{y + 5}" width="{BW}" height="13" rx="2" fill="#f3f2ef"/>')
            d.add(f'<rect x="{BX}" y="{y + 5}" width="{max(1.5, p_t * BW):.1f}" height="13" rx="2" fill="{BLUE}"/>')
            d.text(BX + BW + 6, y + 16, f"{p_t:.0%}" if p_t >= 0.01 else (f"{p_t:.1%}" if p_t >= 0.001 else "<0.1%"), "mb", "start")
            guess = tok.decode([probs.argmax().item()]).strip()
            d.text(BX + BW + 64, y + 16, guess, "m", "start")
            y += 30
        y += 34
    d.text(40, y - 18, "Perturbing the verb or the noun breaks the prediction: without “pet” the model no longer expects an animal, and without “dog”", "s", "start")
    d.text(40, y - 2, "it still expects one but is unsure which (28%). Perturbing words like “park”, “big”, “garden” or “shiny” changes almost nothing.", "s", "start")
    d.save("word_importance.svg")


# ---------------------------------------------------------------------------------------------------------
# 9. Teacher-forced vs. free-running: where each input word comes from (needs a checkpoint)
# ---------------------------------------------------------------------------------------------------------
WALK_TEXT = "Once upon a time, there was a unique bird named Bob. Bob loved to race with his friends."
WALK_PROMPT, WALK_STEPS = 10, 9  # true tokens given first; guesses shown


def teacher_forcing_figure(ckpt_path: Path):
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.data import load_tokenizer
    from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint

    model = model_from_checkpoint(load_checkpoint(ckpt_path)).eval()
    tok = load_tokenizer()
    ids, P, N = tok.encode(WALK_TEXT), WALK_PROMPT, WALK_STEPS
    with torch.no_grad():
        forced = model(torch.tensor([ids]))[0].argmax(dim=-1).tolist()  # one pass: every position sees the real prefix
        context, free = ids[:P], []
        for _ in range(N):  # one token at a time, feeding back the model's own guess (greedy)
            nxt = model(torch.tensor([context]))[0, -1].argmax().item()
            free.append(nxt)
            context.append(nxt)
    w = lambda i: tok.decode([i]).strip()
    real_next = ids[P:P + N]
    tf_inputs, tf_guesses = ids[P - 1:P - 1 + N], [forced[P - 1 + k] for k in range(N)]
    fr_inputs, fr_guesses = [ids[P - 1]] + free[:-1], free

    COL, X0, BW, BH = 72, 190, 60, 26
    GOOD, BAD, ORANGE = "#0ca30c", "#d03b3b", "#eb6834"
    cx = lambda k: X0 + k * COL + BW / 2
    d = SVG(X0 + N * COL + 30, 520, "Teacher-forced vs. free-running")
    d.text(40, 38, "Teacher-forced vs. free-running: where does each input word come from?", "t", "start")
    d.text(40, 60, f"Prompt: “{tok.decode(ids[:P])}”. Each column is one step: the model reads the input word (with everything", "s", "start")
    d.text(40, 76, "before it) and guesses the next word.", "s", "start")

    def box(k, y, word, fill, stroke):
        d.add(f'<rect x="{X0 + k * COL}" y="{y}" width="{BW}" height="{BH}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        d.text(cx(k), y + 17, word, "mb")

    # --- teacher-forced
    y1 = 116
    d.text(40, y1 - 14, "Teacher-forced (training)", "b", "start")
    d.text(40, y1 + 17, "input: the real text", "s", "start")
    d.text(40, y1 + 73, "model's guess", "s", "start")
    for k in range(N):
        box(k, y1, w(tf_inputs[k]), "#f3f2ef", "#c3c2b7")
        d.path(f"M{cx(k)},{y1 + BH} V{y1 + 54}")
        ok = tf_guesses[k] == real_next[k]
        box(k, y1 + 56, w(tf_guesses[k]), "#ffffff", GOOD if ok else BAD)
        d.text(cx(k), y1 + 56 + BH + 15, "✓" if ok else f"✗ real: {w(real_next[k])}", "s", "middle",
               f' style="fill:{GOOD if ok else BAD};font-weight:600"')

    # --- free-running
    y2 = 300
    d.text(40, y2 - 14, "Free-running (generation)", "b", "start")
    d.text(40, y2 + 17, "input: its own last guess", "s", "start")
    d.text(40, y2 + 73, "model's guess", "s", "start")
    real_inputs = ids[P - 1:P - 1 + N]
    for k in range(N):
        off = fr_inputs[k] != real_inputs[k]  # the input is no longer the real text
        box(k, y2, w(fr_inputs[k]), "#fdeee6" if off else "#f3f2ef", ORANGE if off else "#c3c2b7")
        d.path(f"M{cx(k)},{y2 + BH} V{y2 + 54}")
        box(k, y2 + 56, w(fr_guesses[k]), "#ffffff", "#52514e")
        if k + 1 < N:  # the guess becomes the next input
            d.add(f'<path d="M{cx(k) + BW / 2 - 2},{y2 + 62} C{cx(k) + COL / 2 + 8},{y2 + 46} {cx(k) + COL / 2 - 8},{y2 + 40} '
                  f'{cx(k + 1) - BW / 2 + 6},{y2 + BH + 2}" fill="none" stroke="{ORANGE}" stroke-width="2.5" marker-end="url(#aho)"/>')
    d.text(40, y2 + 119, "real text", "s", "start")
    d.text(40, y2 + 133, "(for comparison)", "s", "start")
    for k in range(N):
        d.add(f'<rect x="{X0 + k * COL}" y="{y2 + 102}" width="{BW}" height="{BH}" rx="5" fill="#ffffff" '
              'stroke="#c3c2b7" stroke-width="1.2" stroke-dasharray="4 3"/>')
        d.text(cx(k), y2 + 119, w(real_inputs[k]), "m")
    first_off = next((k for k in range(N) if fr_inputs[k] != real_inputs[k]), N)

    d.text(40, 470, "Teacher-forced: each mistake is forgotten, because the next input is the real word again.", "s", "start")
    d.text(40, 486, f"Free-running: each guess (orange arrow) becomes the next input. From step {first_off + 1} on, the inputs differ from", "s", "start")
    d.text(40, 502, f"the real text (orange boxes), and the model writes its own story: “{tok.decode(free).strip()}…”.", "s", "start")
    d.save("teacher_forcing.svg")


# ---------------------------------------------------------------------------------------------------------
# 10. The same story, teacher-forced, through tiny and OpenAI's GPT-2 (needs a checkpoint and GPT-2's weights)
# ---------------------------------------------------------------------------------------------------------
def tiny_vs_gpt2_figure(ckpt_path: Path):
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.data import load_tokenizer
    from gpt.model.pretrained import load_hf_gpt2
    from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint

    tok = load_tokenizer()
    ids, P = tok.encode(WALK_TEXT), WALK_PROMPT
    N = len(ids) - P
    models = [("tiny", model_from_checkpoint(load_checkpoint(ckpt_path)).eval()), ("GPT-2", load_hf_gpt2("gpt2"))]
    guesses = {}
    for name, model in models:
        with torch.no_grad():
            pred = model(torch.tensor([ids]))[0].argmax(dim=-1).tolist()  # teacher-forced: one pass over the real text
        guesses[name] = [pred[P - 1 + k] for k in range(N)]
    w = lambda i: tok.decode([i]).strip()
    real_next, inputs = ids[P:], ids[P - 1:-1]

    COL, X0, BW, BH = 72, 170, 64, 26
    GOOD, BAD = "#0ca30c", "#d03b3b"
    cx = lambda k: X0 + k * COL + BW / 2
    d = SVG(X0 + N * COL + 30, 330, "The same story through tiny and GPT-2")
    d.text(40, 38, "The same story through both models, teacher-forced", "t", "start")
    d.text(40, 60, f"Prompt: “{tok.decode(ids[:P])}”. Both models read the real text and guess each next word.", "s", "start")
    y = 96
    d.text(40, y + 17, "input: the real text", "s", "start")
    for k in range(N):
        d.add(f'<rect x="{X0 + k * COL}" y="{y}" width="{BW}" height="{BH}" rx="5" fill="#f3f2ef" stroke="#c3c2b7" stroke-width="1.5"/>')
        d.text(cx(k), y + 17, w(inputs[k]), "mb")
    for r, (name, _) in enumerate(models):
        yy = y + 60 + r * 76
        d.text(40, yy + 17, f"{name}'s guess", "b", "start")
        for k in range(N):
            ok = guesses[name][k] == real_next[k]
            d.add(f'<rect x="{X0 + k * COL}" y="{yy}" width="{BW}" height="{BH}" rx="5" fill="#ffffff" '
                  f'stroke="{GOOD if ok else BAD}" stroke-width="1.5"/>')
            d.text(cx(k), yy + 17, w(guesses[name][k]), "mb")
            d.text(cx(k), yy + BH + 15, "✓" if ok else f"✗ {w(real_next[k])}", "s", "middle",
                   f' style="fill:{GOOD if ok else BAD};font-weight:600;font-size:11px"')
    d.text(40, 312, "✗ shows the real next word. tiny was trained on TinyStories; OpenAI's GPT-2 on WebText, which has no TinyStories.", "s", "start")
    d.save("tiny_vs_gpt2.svg")


# ---------------------------------------------------------------------------------------------------------
# 11. The causal mask: scores -> future set to -inf -> softmax (one real head; needs a checkpoint)
# ---------------------------------------------------------------------------------------------------------
MASK_TEXT, MASK_LAYER, MASK_HEAD = "Tom saw a big dog", 3, 5  # a head whose weights spread over several words


def causal_mask_figure(ckpt_path: Path):
    import math
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gpt.data import load_tokenizer
    from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint

    model = model_from_checkpoint(load_checkpoint(ckpt_path)).eval()
    tok = load_tokenizer()
    target = model.blocks[MASK_LAYER - 1].attn
    kept = {}

    def forward_keeping_scores(self, x):  # same math as CausalSelfAttention.forward, but keeps the raw scores
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self is target:
            kept["scores"] = scores[0, MASK_HEAD - 1]
        att = F.softmax(scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf")), dim=-1)
        return self.c_proj((att @ v).transpose(1, 2).contiguous().view(B, T, C))

    for blk in model.blocks:
        blk.attn.forward = forward_keeping_scores.__get__(blk.attn)
    ids = tok.encode(MASK_TEXT)
    with torch.no_grad():
        model(torch.tensor([ids]))
    scores = kept["scores"]
    n = len(ids)
    future = ~torch.tril(torch.ones(n, n, dtype=torch.bool))
    masked = scores.masked_fill(future, float("-inf"))
    weights = F.softmax(masked, dim=-1)
    words = [tok.decode([i]).strip() for i in ids]

    CELL, LAB, GAP, Y0 = 46, 46, 92, 148
    MW = LAB + n * CELL
    d = SVG(40 + 3 * MW + 2 * GAP + 10, 486, "The causal mask")
    d.text(40, 38, "The causal mask: a word can only attend to itself and the words before it", "t", "start")
    d.text(40, 60, f"One real attention head (layer {MASK_LAYER}, head {MASK_HEAD}) of the trained model on “{MASK_TEXT}”. "
                   "Row = the word attending (query), column = the word attended to (key).", "s", "start")

    def matrix(x0, title, subtitle, cell):
        y0 = Y0
        d.text(x0 + LAB, y0 - 50, title, "b", "start")
        d.text(x0 + LAB, y0 - 33, subtitle, "s", "start")
        for j, w in enumerate(words):
            d.text(x0 + LAB + j * CELL + CELL / 2, y0 - 8, w, "m")
        for i, w in enumerate(words):
            d.text(x0 + LAB - 6, y0 + i * CELL + CELL / 2 + 4, w, "m", "end")
            for j in range(n):
                fill, text, ink = cell(i, j)
                d.add(f'<rect x="{x0 + LAB + j * CELL}" y="{y0 + i * CELL}" width="{CELL - 2}" height="{CELL - 2}" rx="3" '
                      f'fill="{fill}"/>')
                d.text(x0 + LAB + j * CELL + CELL / 2 - 1, y0 + i * CELL + CELL / 2 + 4, text, "m", "middle",
                       f' style="fill:{ink};font-size:12px"')
        return y0

    FUT = "#f3f2ef"  # the future: above the diagonal
    x1, x2, x3 = 40, 40 + MW + GAP, 40 + 2 * (MW + GAP)
    matrix(x1, "1. scores  Q Kᵀ / √hd", "every pair, including future words",
           lambda i, j: ("#fdeee6" if future[i, j] else "#e8f1fc", f"{scores[i, j]:.1f}", "#0b0b0b"))
    matrix(x2, "2. causal mask", "future words (above the diagonal) → −∞",
           lambda i, j: (FUT, "−∞", "#898781") if future[i, j] else ("#e8f1fc", f"{scores[i, j]:.1f}", "#0b0b0b"))
    matrix(x3, "3. softmax over each row", "−∞ becomes 0; each row sums to 1",
           lambda i, j: (FUT, "0", "#898781") if future[i, j] else
           (f"rgba(42,120,214,{0.08 + 0.92 * weights[i, j].item():.2f})", f"{weights[i, j]:.2f}",
            "#ffffff" if weights[i, j] > 0.5 else "#0b0b0b"))
    ymid = Y0 + n * CELL / 2
    for xa in (x1 + MW, x2 + MW):
        d.path(f"M{xa + 12},{ymid} H{xa + GAP - 12}")
    # point at the example: "saw" would look at the future "dog" most
    i_saw, j_dog = 1, n - 1
    d.add(f'<rect x="{x1 + LAB + j_dog * CELL - 2}" y="{Y0 + i_saw * CELL - 2}" width="{CELL + 2}" height="{CELL + 2}" rx="4" '
          'fill="none" stroke="#eb6834" stroke-width="2"/>')
    yb = Y0 + n * CELL + 34
    d.text(40, yb, f"Without the mask, “{words[i_saw]}” would score the future word “{words[j_dog]}” highest ({scores[i_saw, j_dog]:.1f}, outlined). "
                   "The mask sets every future score to −∞, so after the softmax", "s", "start")
    d.text(40, yb + 16, "its weight is exactly 0, and each row spreads its attention over the current and earlier words only: "
                        "a lower-triangular matrix.", "s", "start")
    d.text(40, yb + 40, "The same mask is applied in every head of every layer; in code it is one masked_fill before the softmax "
                        "(gpt/model/attention.py).", "s", "start")
    d.save("causal_mask.svg")


if Path(ARGS.ckpt).exists():
    causal_mask_figure(Path(ARGS.ckpt))
    position_similarity_figure(Path(ARGS.ckpt))
    word_importance_figure(Path(ARGS.ckpt))
    teacher_forcing_figure(Path(ARGS.ckpt))
    try:
        tiny_vs_gpt2_figure(Path(ARGS.ckpt))
    except OSError as e:  # GPT-2's weights not downloaded and no network
        print(f"skipped tiny_vs_gpt2.svg: could not load OpenAI's GPT-2 ({e})")
    data_dir = Path(__file__).resolve().parents[1] / "data" / "tinystories"
    if (data_dir / "val.bin").exists():
        attention_by_layer_figure(Path(ARGS.ckpt), data_dir)
    else:
        print(f"skipped attention_by_layer.svg: no validation data at {data_dir}")
else:
    print(f"skipped position_similarity.svg and attention_by_layer.svg: no checkpoint at {ARGS.ckpt}")
print("wrote", *sorted(p.name for p in OUT.glob("*.svg")))
