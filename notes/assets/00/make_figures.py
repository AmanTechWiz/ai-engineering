"""Draws every figure for notes/00-history-ai-to-transformers.md.

Run: python notes/assets/00/make_figures.py   (needs matplotlib and numpy)
Figures marked "illustrative" use made-up numbers to show a shape or idea.
Every other number is computed here.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))
INK, ORANGE, GREY = "#141517", "#ff4f00", "#6b7079"
L1, L2, L3, SOFT = "#f3f4f6", "#e3e5e8", "#cfd2d7", "#ffe3d6"

plt.rcParams.update({
    "font.size": 12, "font.family": "DejaVu Sans", "text.color": INK,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "text.parse_math": False,
})


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=INK, size=12, color=INK, weight="normal", lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, weight=weight, linespacing=1.3)


def arrow(ax, a, b, color=INK, lw=1.6, rad=0.0, ms=14, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def save(fig, name, title=None):
    if title:
        fig.suptitle(title, fontsize=15, weight="bold", x=0.01, y=1.04, ha="left")
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# f01 nested circles -------------------------------------------------------
fig, ax = canvas(9, 6, 10, 7)
layers = [
    ("Artificial Intelligence", "any machine doing tasks that look smart: rules, search, learning", L1, INK),
    ("Machine Learning", "the machine learns the rules from examples", L2, INK),
    ("Deep Learning", "machine learning with many-layer neural networks", L3, INK),
    ("Generative AI / LLMs", "deep learning that creates text, code, images", SOFT, ORANGE),
]
for i, (t, s, c, ec) in enumerate(layers):
    m = i * 0.9
    x, y, w, h = 0.2 + m, 0.2 + m * 0.75, 9.6 - 2 * m, 6.6 - 1.5 * m
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=c, ec=ec, lw=2 if i == 3 else 1.2))
    if i < 3:
        ax.text(x + 0.25, y + h - 0.24, t, fontsize=13, weight="bold", va="center")
        ax.text(x + 0.25, y + h - 0.5, s, fontsize=10, color=GREY, va="center")
    else:
        ax.text(x + w / 2, y + h / 2 + 0.3, t, fontsize=14, weight="bold", ha="center", color=ORANGE)
        ax.text(x + w / 2, y + h / 2 - 0.2, "GPT, Claude, Gemini, Llama,\nimage and video generators",
                fontsize=10, ha="center", va="center", color=INK)
save(fig, "f01_nested.png", "AI ⊃ Machine Learning ⊃ Deep Learning ⊃ Generative AI")

# f02 programming vs ML ----------------------------------------------------
fig, ax = canvas(10, 5.2, 10, 5.5)
ax.text(0.3, 5.25, "Traditional programming", fontsize=13, weight="bold")
box(ax, 0.3, 4.2, 1.8, 0.7, "Rules")
box(ax, 0.3, 3.2, 1.8, 0.7, "Data")
box(ax, 3.4, 3.55, 2.2, 1.0, "Program")
box(ax, 6.9, 3.7, 1.8, 0.7, "Answers")
arrow(ax, (2.1, 4.55), (3.4, 4.15)); arrow(ax, (2.1, 3.55), (3.4, 3.95)); arrow(ax, (5.6, 4.05), (6.9, 4.05))
ax.text(4.5, 3.3, "a human writes: if 'free money' in email → spam", fontsize=10, color=GREY, ha="center")
ax.text(0.3, 2.45, "Machine learning", fontsize=13, weight="bold", color=ORANGE)
box(ax, 0.3, 1.35, 1.8, 0.8, "Data\n(emails)")
box(ax, 0.3, 0.3, 1.8, 0.8, "Answers\n(spam / not)")
box(ax, 3.4, 0.75, 2.2, 1.0, "Learning\nalgorithm", fc=SOFT, ec=ORANGE)
box(ax, 6.9, 0.85, 1.8, 0.8, "Rules\n(the model)", ec=ORANGE, weight="bold")
arrow(ax, (2.1, 1.75), (3.4, 1.35)); arrow(ax, (2.1, 0.7), (3.4, 1.15)); arrow(ax, (5.6, 1.25), (6.9, 1.25), color=ORANGE)
ax.text(4.5, 0.45, "it finds the patterns in 100,000 labelled emails", fontsize=10, color=GREY, ha="center")
save(fig, "f02_programming_vs_ml.png", "Flip the arrows: ML learns the rules from examples")

# f03 timeline (two zoom levels) --------------------------------------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9.5))


def timeline(ax, x0, x1, bands, events, title):
    ax.set_xlim(x0, x1); ax.set_ylim(-3.4, 3.4); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    for s, e, label, c, ec in bands:
        ax.add_patch(Rectangle((s, -0.45), e - s, 0.9, fc=c, ec=ec, lw=1,
                               hatch="///" if "winter" in label else None))
        ax.text((s + e) / 2, 0, label, ha="center", va="center", fontsize=10, linespacing=1.1)
    pattern = [1.3, -1.3, 2.4, -2.4]
    for i, (yr, label, hot) in enumerate(events):
        lv = pattern[i % 4]
        col = ORANGE if hot else INK
        ax.plot([yr, yr], [0.45 if lv > 0 else -0.45, lv - (0.15 if lv > 0 else -0.15)], color=col, lw=1)
        ax.plot(yr, 0.45 if lv > 0 else -0.45, "o", color=col, ms=5)
        ax.text(yr, lv, label, ha="center", va="bottom" if lv > 0 else "top", fontsize=10.5,
                color=col, weight="bold" if hot else "normal", linespacing=1.15)


timeline(a1, 1945, 2013,
         [(1956, 1974, "Symbolic AI\n(hand-written rules)", L2, GREY),
          (1974, 1980, "AI winter", "white", GREY),
          (1980, 1987, "Expert\nsystems", L2, GREY),
          (1987, 1993, "AI winter", "white", GREY),
          (1993, 2011.5, "Statistical machine learning\n(learn from data, hand-picked features)", L3, GREY)],
         [(1950, "1950\nTuring: can\nmachines think?", False),
          (1956, "1956\n'Artificial\nIntelligence' named", False),
          (1958, "1958\nPerceptron:\nfirst learning neuron", False),
          (1969, "1969\nPerceptron's limits\nshown → hype dies", False),
          (1980, "1980s\nExpert systems\nboom", False),
          (1986, "1986\nBackpropagation\npopularised", True),
          (1997, "1997\nLSTM · Deep Blue\nbeats Kasparov", False),
          (2006, "2006\nDeep learning\nrevival begins", False),
          (2009, "2009\nImageNet:\n14M labelled images", False)],
         "1950–2011: rules, two AI winters, then learning from data")
timeline(a2, 2010.6, 2026.4,
         [(2011, 2017, "Deep learning", "#ffd2bf", GREY),
          (2017, 2022, "Transformers", "#ffb08f", ORANGE),
          (2022, 2026.4, "LLM assistants\nand agents", "#ff8a5c", ORANGE)],
         [(2012, "2012\nAlexNet wins ImageNet", True),
          (2013, "2013\nword2vec", False),
          (2014, "2014\nSeq2seq + attention", False),
          (2015, "2015\nResNet (very\ndeep nets)", False),
          (2016, "2016\nAlphaGo", False),
          (2017, "2017\nTRANSFORMER\n'Attention Is All\nYou Need'", True),
          (2018, "2018\nGPT-1 · BERT", False),
          (2019, "2019\nGPT-2", False),
          (2020, "2020\nGPT-3 (175B)\nscaling laws", False),
          (2022, "2022\nChatGPT\n(RLHF)", True),
          (2023, "2023\nGPT-4 · Claude\nLlama · tool use", False),
          (2024, "2024\nReasoning models\nMCP · computer use", False),
          (2025.4, "2025+\nAgents in\nreal products", False)],
         "2012–today, zoomed in: deep learning → Transformers → LLMs")
fig.tight_layout()
save(fig, "f03_timeline.png")

# f04 why 2012 ------------------------------------------------------------
fig, ax = canvas(11, 4.2, 11, 4.4)
for i, (t, s) in enumerate([("Big data", "ImageNet: 14 million\nlabelled images"),
                            ("Fast hardware", "GPUs (made for games)\ndo the maths in parallel"),
                            ("Better tricks", "ReLU, dropout,\nmore layers")]):
    y = 3.0 - i * 1.35
    box(ax, 0.2, y, 3.6, 1.05, f"{t}\n", weight="bold", size=13)
    ax.text(2.0, y + 0.33, s, ha="center", va="center", fontsize=10, color=GREY)
    arrow(ax, (3.8, y + 0.52), (6.3, 2.2), color=GREY)
ax.add_patch(FancyBboxPatch((6.3, 1.4), 4.4, 1.6, boxstyle="round,pad=0.02,rounding_size=0.1", fc=SOFT, ec=ORANGE, lw=1.5))
ax.text(8.5, 2.6, "AlexNet, 2012", ha="center", va="center", fontsize=14, weight="bold")
ax.text(8.5, 1.65, "top-5 error 15.3%\nvs 26.2% for the next best", ha="center", fontsize=11)
save(fig, "f04_why_2012.png", "Why deep learning took off in 2012: three ingredients arrived together")

# f05 RNN vs Transformer -----------------------------------------------------
words = ["The", "cat", "that", "the", "dog", "chased", "was", "black"]
fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
ax = axes[0]; ax.set_xlim(0, 11); ax.set_ylim(0, 3); ax.axis("off")
ax.set_title("RNN: reads one word at a time and passes a small memory (h) along", loc="left", fontsize=12)
for i, w in enumerate(words):
    x = 0.6 + i * 1.3
    ax.text(x, 2.4, w, ha="center", fontsize=12)
    arrow(ax, (x, 2.3), (x, 1.85), color=GREY, ms=10)
    ax.add_patch(FancyBboxPatch((x - 0.4, 1.0), 0.8, 0.8, boxstyle="round,pad=0.05", fc=L2, ec=GREY))
    ax.text(x, 1.4, "h", ha="center", va="center", fontsize=12)
    if i < len(words) - 1:
        arrow(ax, (x + 0.45, 1.4), (x + 0.85, 1.4), color=GREY, ms=10)
ax.text(0.2, 0.3, "Slow: step 8 must wait for step 7.    Forgets: by 'was', the memory of 'cat' has faded.",
        fontsize=11, color=GREY)
ax = axes[1]; ax.set_xlim(0, 11); ax.set_ylim(0, 3); ax.axis("off")
ax.set_title("Transformer: 'was' looks at every word directly (attention weights add up to 1)",
             loc="left", fontsize=12)
weights = [0.02, 0.71, 0.03, 0.04, 0.15, 0.05, None, 0.00]
for i, w in enumerate(words):
    x = 0.6 + i * 1.3
    ax.text(x, 0.6, w, ha="center", fontsize=12, weight="bold" if i == 1 else "normal",
            color=ORANGE if i == 1 else INK)
    a = weights[i]
    if a is not None and i < 6:
        ax.add_patch(FancyArrowPatch((x, 0.95), (8.4, 2.2), arrowstyle="-", lw=0.6 + 7 * a,
                                     color=ORANGE if a > 0.5 else GREY, alpha=min(1.0, 0.35 + a)))
        ax.text(x, 0.15, f"{a:.2f}", ha="center", fontsize=10, color=ORANGE if a > 0.5 else GREY)
ax.add_patch(FancyBboxPatch((7.9, 2.2), 1.0, 0.55, boxstyle="round,pad=0.05", fc=SOFT, ec=ORANGE))
ax.text(8.4, 2.47, "was", ha="center", va="center", fontsize=12, weight="bold")
ax.text(0.2, 2.75, "All words are handled at once, so GPUs run it in parallel and it scales.",
        fontsize=11, color=GREY)
ax.text(10.9, 0.15, "illustrative weights", fontsize=9, color=GREY, ha="right")
fig.tight_layout()
save(fig, "f05_rnn_vs_transformer.png")

# f06 attention heatmap (illustrative) ----------------------------------------
toks = ["The", "cat", "sat", "on", "the", "mat", "because", "it", "was", "tired"]
n = len(toks)
rng = np.random.default_rng(7)
A = np.zeros((n, n))
for i in range(n):
    A[i, : i + 1] = rng.uniform(0.2, 1.0, i + 1)
    A[i, i] += 1.0
boost = {(2, 1): 4, (5, 4): 3, (5, 3): 2, (7, 1): 9, (8, 7): 5, (9, 7): 4, (9, 1): 4, (6, 2): 2}
for (i, j), v in boost.items():
    A[i, j] += v
A = A / A.sum(axis=1, keepdims=True)
masked = np.ma.masked_where(np.triu(np.ones((n, n)), 1) == 1, A)
fig, ax = plt.subplots(figsize=(8.5, 7.5))
cmap = matplotlib.colormaps["Oranges"].copy(); cmap.set_bad(L1)
ax.imshow(masked, cmap=cmap, vmin=0, vmax=0.7)
ax.set_xticks(range(n), toks, rotation=45, ha="right"); ax.set_yticks(range(n), toks)
ax.set_xlabel("…looks at this earlier word (key)"); ax.set_ylabel("This word (query)…")
for i in range(n):
    for j in range(i + 1):
        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if A[i, j] > 0.4 else INK)
ax.add_patch(Rectangle((-0.5, 6.5), n, 1, fill=False, ec=INK, lw=2))
ax.text(n - 0.4, 7, "← 'it' mostly looks at 'cat'", va="center", fontsize=11, weight="bold")
ax.text(n - 0.4, 2, "grey = future words,\nhidden while generating", va="center", fontsize=9, color=GREY)
ax.spines[:].set_visible(False)
save(fig, "f06_attention_matrix.png", "Attention as a table: each row adds up to 1 (illustrative weights)")

# f07 three stages -----------------------------------------------------------
fig, ax = canvas(13, 5.2, 13, 5.4)
stages = [("1. Pretraining", "read trillions of tokens\nof internet, books, code",
           "task: predict the next token", "→ base model:\nknows a lot, just rambles", "cost: $$$$$, months", L2, GREY),
          ("2. Instruction tuning", "train on thousands of\nquestion → good answer pairs",
           "task: answer like an assistant", "→ follows\ninstructions", "cost: $$", L2, GREY),
          ("3. RLHF / preferences", "people (or AI) rank\ntwo answers: A or B?",
           "task: prefer the better answer", "→ helpful, safer\nchat assistant", "cost: $$", SOFT, ORANGE)]
for i, (t, d, task, res, cost, fc, ec) in enumerate(stages):
    x = 0.2 + i * 4.3
    ax.add_patch(FancyBboxPatch((x, 0.9), 3.8, 4.0, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.5))
    ax.text(x + 0.2, 4.55, t, fontsize=13, weight="bold")
    ax.text(x + 0.2, 3.85, d, fontsize=10.5, va="center")
    ax.text(x + 0.2, 3.05, task, fontsize=10.5, va="center", style="italic")
    ax.text(x + 0.2, 2.2, res, fontsize=11, va="center", weight="bold")
    ax.text(x + 0.2, 1.2, cost, fontsize=10, color=GREY)
    if i < 2:
        arrow(ax, (x + 3.85, 2.9), (x + 4.25, 2.9), ms=16)
ax.text(0.2, 0.35, "As an applied AI engineer you mostly USE the finished model through an API. "
        "Fine-tuning = doing a small stage 2 yourself on your own data.", fontsize=11, color=ORANGE)
save(fig, "f07_three_stages.png", "How a chat model like ChatGPT or Claude is made")

# f08 neuron ---------------------------------------------------------------
fig, ax = canvas(12, 5.2, 12, 5.4)
ins = [("sunny", 1, 3), ("raining", 0, -5), ("tired", 1, -2)]
for i, (name, v, w) in enumerate(ins):
    y = 4.3 - i * 1.5
    ax.add_patch(Circle((1.0, y), 0.42, fc=L2, ec=INK))
    ax.text(1.0, y, str(v), ha="center", va="center", fontsize=14, weight="bold")
    ax.text(1.0, y - 0.65, f"x{i+1} = {name}", ha="center", fontsize=10, color=GREY)
    arrow(ax, (1.45, y), (4.55, 2.8), color=GREY)
    ax.text(2.6, y + (2.8 - y) * 0.35 + 0.18, f"w{i+1} = {w:+d}", fontsize=11, color=ORANGE, weight="bold")
ax.add_patch(Circle((5.2, 2.8), 0.65, fc="white", ec=INK, lw=2))
ax.text(5.2, 2.8, "Σ", ha="center", va="center", fontsize=22)
ax.text(5.2, 1.65, "1·3 + 0·(−5) + 1·(−2) + b\n= 1   (bias b = 0)", ha="center", fontsize=10)
arrow(ax, (5.85, 2.8), (7.2, 2.8))
box(ax, 7.2, 2.25, 1.9, 1.1, "ReLU\nmax(0, z)", fc=L2)
arrow(ax, (9.1, 2.8), (10.2, 2.8))
ax.add_patch(Circle((10.8, 2.8), 0.55, fc=SOFT, ec=ORANGE, lw=2))
ax.text(10.8, 2.8, "1", ha="center", va="center", fontsize=16, weight="bold")
ax.text(10.8, 1.75, "output > 0\n→ go outside", ha="center", fontsize=10)
ax.text(0.3, 0.2, "The weights (orange) are what training learns. The bias shifts how easily it fires.",
        fontsize=11, color=GREY)
save(fig, "f08_neuron.png", "One artificial neuron: weigh the inputs, add them up, apply an activation")

# f09 activations ----------------------------------------------------------
x = np.linspace(-5, 5, 400)
gelu = 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (name, y, note) in zip(axs, [("Sigmoid", 1 / (1 + np.exp(-x)), "squashes to 0…1"),
                                     ("Tanh", np.tanh(x), "squashes to −1…1"),
                                     ("ReLU", np.maximum(0, x), "negatives → 0\n(most common)"),
                                     ("GELU", gelu, "smooth ReLU,\nused in Transformers")]):
    ax.axhline(0, color=L3, lw=1); ax.axvline(0, color=L3, lw=1)
    ax.plot(x, y, color=ORANGE if name in ("ReLU", "GELU") else INK, lw=2.5)
    ax.set_title(name, fontsize=13, weight="bold")
    ax.text(0.04, 0.96, note, transform=ax.transAxes, va="top", fontsize=10, color=GREY)
    ax.set_xlabel("input z")
fig.tight_layout()
save(fig, "f09_activations.png", "Activation functions bend the straight line, so networks can learn curves")

# f10 network --------------------------------------------------------------
fig, ax = canvas(12, 6, 12, 6.2)
sizes = [3, 4, 4, 2]
xs = [1.5, 4.5, 7.5, 10.5]
pos = []
for x, s in zip(xs, sizes):
    ys = np.linspace(4.9, 1.6, s) if s > 1 else [3.2]
    if s == 3: ys = [4.4, 3.25, 2.1]
    if s == 2: ys = [3.9, 2.6]
    pos.append([(x, y) for y in ys])
for a, b in zip(pos[:-1], pos[1:]):
    for p in a:
        for q in b:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=L3, lw=1, zorder=1)
for li, layer in enumerate(pos):
    for ni, (x, y) in enumerate(layer):
        hot = li == 3 and ni == 0
        ax.add_patch(Circle((x, y), 0.3, fc=SOFT if hot else ("white" if li else L2),
                            ec=ORANGE if hot else INK, lw=1.5, zorder=2))
ax.text(10.95, 3.9, "cat 0.92", va="center", fontsize=12, weight="bold", color=ORANGE)
ax.text(10.95, 2.6, "dog 0.08", va="center", fontsize=12)
for x, lab in zip(xs, ["input\n(pixel values)", "hidden layer 1\n(finds edges)", "hidden layer 2\n(finds shapes)", "output\n(cat or dog?)"]):
    ax.text(x, 0.9, lab, ha="center", fontsize=10.5, color=GREY)
ax.text(0.2, 0.15, "This tiny net has 46 learnable numbers (36 weights + 10 biases). GPT-3 has 175,000,000,000.",
        fontsize=11)
save(fig, "f10_network.png", "A neural network: layers of neurons, each layer builds on the one before")

# f11 cross-entropy ---------------------------------------------------------
p = np.linspace(0.01, 1, 300)
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(p, -np.log(p), color=INK, lw=2.5)
for pv, c in [(0.9, ORANGE), (0.5, GREY), (0.1, GREY)]:
    ax.plot(pv, -math.log(pv), "o", color=c, ms=9)
    ax.annotate(f"p = {pv} → loss {-math.log(pv):.2f}", (pv, -math.log(pv)), xytext=(12, 10),
                textcoords="offset points", fontsize=11, color=c, weight="bold" if c == ORANGE else "normal")
ax.set_xlabel("probability the model gave to the RIGHT answer"); ax.set_ylabel("loss")
ax.set_ylim(0, 4.8)
save(fig, "f11_cross_entropy.png", "Cross-entropy loss = −log(p): confident and right is cheap, confident and wrong is expensive")

# f12 training loop --------------------------------------------------------
fig, ax = canvas(10, 6.4, 10, 6.6)
nodes = {"f": (3.3, 5.0, "1. FORWARD", "input → network → prediction"),
         "l": (6.6, 3.0, "2. LOSS", "how wrong is the prediction?"),
         "b": (3.3, 0.9, "3. BACKWARD (backprop)", "how much did each weight\ncause the error? (gradients)"),
         "u": (0.1, 3.0, "4. UPDATE", "nudge each weight downhill:\nw = w − lr × gradient")}
for k, (x, y, t, s) in nodes.items():
    hot = k in ("b", "u")
    ax.add_patch(FancyBboxPatch((x, y), 3.3, 1.2, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=SOFT if hot else L2, ec=ORANGE if hot else GREY, lw=1.5))
    ax.text(x + 1.65, y + 0.85, t, ha="center", fontsize=11.5, weight="bold")
    ax.text(x + 1.65, y + 0.38, s, ha="center", va="center", fontsize=9.5, linespacing=1.15)
arrow(ax, (6.6, 5.6), (8.25, 4.2), rad=-0.3)
arrow(ax, (8.25, 3.0), (6.6, 1.5), rad=-0.3)
arrow(ax, (3.3, 1.5), (1.75, 3.0), rad=-0.3)
arrow(ax, (1.75, 4.2), (3.3, 5.6), rad=-0.3)
ax.text(5.0, 3.6, "repeat", ha="center", fontsize=14, weight="bold")
ax.text(5.0, 3.0, "for every batch of examples,\nfor many epochs", ha="center", va="center", fontsize=10, color=GREY)
save(fig, "f12_training_loop.png", "The training loop: the whole of deep learning is this cycle, repeated")

# f13 under / overfitting (illustrative) ---------------------------------------
rng = np.random.default_rng(3)
xd = np.linspace(0, 1, 12)
yd = np.sin(2 * np.pi * xd) + rng.normal(0, 0.18, xd.size)
xx = np.linspace(0, 1, 300)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (deg, t, c) in zip(axs[:3], [(1, "Underfit: too simple", GREY), (3, "Good fit", ORANGE), (9, "Overfit: memorised the noise", INK)]):
    coef = np.polyfit(xd, yd, deg)
    ax.plot(xx, np.clip(np.polyval(coef, xx), -2, 2), color=c, lw=2.5)
    ax.plot(xd, yd, "o", color=INK, ms=5)
    ax.set_ylim(-2, 2); ax.set_title(t, fontsize=12, weight="bold"); ax.set_xticks([]); ax.set_yticks([])
ep = np.arange(0, 60)
train = 2.4 * np.exp(-ep / 10) + 0.1
val = 2.4 * np.exp(-ep / 10) + 0.2 + 0.0009 * np.maximum(0, ep - 18) ** 2
ax = axs[3]
ax.plot(ep, train, color=GREY, lw=2, label="training loss")
ax.plot(ep, val, color=ORANGE, lw=2.5, label="validation loss")
best = int(np.argmin(val))
ax.axvline(best, color=INK, ls="--", lw=1)
ax.text(best + 1, 2.0, "stop here", fontsize=10)
ax.set_xlabel("epochs"); ax.set_title("Watch validation loss", fontsize=12, weight="bold")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "f13_fitting.png", "Learning vs memorising (illustrative data)")

# f14 gradient descent, real numbers --------------------------------------------
def loss_fn(w):
    return (2 * w - 6) ** 2


ww = np.linspace(-0.2, 5.2, 300)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(ww, loss_fn(ww), color=INK, lw=2.5)
w, lr, path = 1.0, 0.1, []
for _ in range(5):
    path.append(w)
    w = w - lr * (2 * (2 * w - 6) * 2)
for i, wv in enumerate(path):
    ax.plot(wv, loss_fn(wv), "o", color=ORANGE, ms=10, zorder=3)
    if i < len(path) - 1:
        ax.annotate("", (path[i + 1], loss_fn(path[i + 1])), (wv, loss_fn(wv)),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, connectionstyle="arc3,rad=-0.3"))
ax.text(1.6, 24, "\n".join(f"step {i}:  w = {v:.2f}   loss = {loss_fn(v):.2f}" for i, v in enumerate(path)),
        fontsize=10.5, va="top", family="DejaVu Sans Mono")
ax.text(0.9, 17.2, "start", fontsize=10.5, ha="right")
ax.annotate("minimum: w = 3, loss = 0", (3, 0), xytext=(3.7, 5), fontsize=11,
            arrowprops=dict(arrowstyle="-|>", color=INK))
ax.set_xlabel("weight w"); ax.set_ylabel("loss = (2w − 6)²"); ax.set_ylim(-1, 26)
save(fig, "f14_gradient_descent.png", "Gradient descent on pred = w·2, target 6, learning rate 0.1 (real numbers)")

# f15 learning rates -----------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (lr, t) in zip(axs, [(0.02, "lr 0.02: too small, crawls"), (0.1, "lr 0.1: just right"),
                             (0.24, "lr 0.24: too big, zig-zags"), (0.27, "lr 0.27: far too big, explodes")]):
    w, path = 1.0, []
    for _ in range(9):
        path.append(w)
        w = w - lr * (2 * (2 * w - 6) * 2)
    lo, hi = min(path + [3]) - 0.5, max(path + [3]) + 0.5
    xs_ = np.linspace(lo, hi, 300)
    ax.plot(xs_, loss_fn(xs_), color=L3, lw=2)
    ax.plot(path, [loss_fn(v) for v in path], "-o", color=ORANGE if lr == 0.1 else INK, ms=4, lw=1.2)
    ax.set_title(t, fontsize=11.5, weight="bold")
    ax.set_xlabel("w"); ax.set_yticks([])
    ax.text(0.03, 0.95, f"after 8 steps:\nloss = {loss_fn(path[-1]):.2f}", transform=ax.transAxes, va="top", fontsize=9.5, color=GREY)
fig.tight_layout()
save(fig, "f15_learning_rates.png", "Same problem, different learning rates (9 points = start + 8 steps)")

# f16 backprop through two weights ------------------------------------------------
x_, w1, w2, t_ = 1.0, 2.0, 3.0, 10.0
h_ = w1 * x_; y_ = w2 * h_; L_ = (y_ - t_) ** 2
dy = 2 * (y_ - t_); dw2 = dy * h_; dh = dy * w2; dw1 = dh * x_
fig, ax = canvas(13, 5.6, 13, 5.8)
nodes = [(0.9, f"x = {x_:g}"), (3.6, f"h = {h_:g}"), (6.3, f"y = {y_:g}"), (9.0, f"loss = {L_:g}")]
for x, lab in nodes:
    box(ax, x - 0.9, 2.6, 1.8, 0.8, lab, weight="bold", fc=L2 if "loss" not in lab else SOFT,
        ec=GREY if "loss" not in lab else ORANGE)
for (xa, _), (xb, _), lab in zip(nodes[:-1], nodes[1:], ["× w1 (= 2)", "× w2 (= 3)", "(y − 10)²"]):
    arrow(ax, (xa + 0.9, 3.15), (xb - 0.9, 3.15))
    ax.text((xa + xb) / 2, 3.7, lab, ha="center", fontsize=11, weight="bold")
for (xa, _), (xb, _) in zip(nodes[:-1], nodes[1:]):
    arrow(ax, (xb - 0.9, 2.8), (xa + 0.9, 2.8), color=ORANGE)
ax.text(0.1, 5.3, "FORWARD (black, left → right): compute the prediction and the loss", fontsize=11.5, weight="bold")
ax.text(0.1, 4.75, "x = 1 → h = 2·1 = 2 → y = 3·2 = 6 → loss = (6 − 10)² = 16", fontsize=11)
ax.text(0.1, 2.0, "BACKWARD (orange, right → left): chain rule, multiply local slopes as you go", fontsize=11.5,
        weight="bold", color=ORANGE)
grads = [f"dL/dy = 2(y − 10) = {dy:g}",
         f"dL/dw2 = dL/dy × h = {dy:g} × {h_:g} = {dw2:g}",
         f"dL/dh = dL/dy × w2 = {dy:g} × {w2:g} = {dh:g}",
         f"dL/dw1 = dL/dh × x = {dh:g} × {x_:g} = {dw1:g}"]
for i, g in enumerate(grads):
    ax.text(0.3 + (i % 2) * 6.3, 1.4 - (i // 2) * 0.55, g, fontsize=11)
lr_ = 0.01
nw1, nw2 = w1 - lr_ * dw1, w2 - lr_ * dw2
nL = (nw2 * nw1 * x_ - t_) ** 2
ax.text(0.1, 0.05, f"Update with lr 0.01: w1 = {nw1:.2f}, w2 = {nw2:.2f} → new loss = {nL:.2f} (was {L_:g})",
        fontsize=11.5, weight="bold")
ax.text(10.5, 3.0, "target = 10", fontsize=11, color=GREY, va="center")
save(fig, "f16_backprop_chain.png", "Backprop through two weights (real numbers)")

# f17 NLP evolution ------------------------------------------------------------
fig, ax = canvas(14, 3.8, 14, 4)
steps = [("1950s–90s", "Rules", "linguists write\ngrammar rules"),
         ("1990s–2000s", "Statistics", "count words:\nbag of words, n-grams"),
         ("2013", "Word embeddings", "word2vec:\nmeaning as vectors"),
         ("2014–17", "RNNs / LSTMs", "read in order,\ncarry a memory"),
         ("2017 →", "Transformers", "attention over\nall words → LLMs")]
for i, (when, t, s) in enumerate(steps):
    x = 0.1 + i * 2.8
    hot = i == 4
    ax.add_patch(FancyBboxPatch((x, 0.5 + i * 0.3), 2.5, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=SOFT if hot else L2, ec=ORANGE if hot else GREY, lw=1.5))
    ax.text(x + 0.15, 2.45 + i * 0.3, when, fontsize=10, color=GREY)
    ax.text(x + 0.15, 1.95 + i * 0.3, t, fontsize=12.5, weight="bold", color=ORANGE if hot else INK)
    ax.text(x + 0.15, 1.15 + i * 0.3, s, fontsize=10, va="center")
save(fig, "f17_nlp_evolution.png", "How computers learned to handle language")

# f18 one-hot vs embeddings (illustrative values) ------------------------------------
vocab = ["cat", "dog", "pizza", "king", "queen"]
emb = np.array([[0.8, 0.7, -0.1, 0.0], [0.7, 0.8, -0.2, 0.1], [-0.6, 0.1, 0.9, -0.3],
                [0.1, -0.5, -0.2, 0.9], [0.2, -0.4, -0.1, 0.85]])
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [5, 4]})
a.imshow(np.eye(5), cmap=matplotlib.colors.ListedColormap(["white", INK]))
for i in range(5):
    for j in range(5):
        a.text(j, i, "1" if i == j else "0", ha="center", va="center", color="white" if i == j else GREY)
a.set_yticks(range(5), vocab); a.set_xticks(range(5), [f"slot {i+1}" for i in range(5)], fontsize=9)
a.set_title("One-hot: one slot per word in the vocabulary\nno notion of similarity; 100k words → 100k slots",
            fontsize=11, loc="left")
b.imshow(emb, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(5):
    for j in range(4):
        b.text(j, i, f"{emb[i, j]:+.1f}", ha="center", va="center", fontsize=10)
b.set_yticks(range(5), vocab); b.set_xticks(range(4), [f"dim {i+1}" for i in range(4)], fontsize=9)
b.set_title("Embedding: a short list of learned numbers\ncat ≈ dog, king ≈ queen (illustrative)",
            fontsize=11, loc="left")
for s in list(a.spines.values()) + list(b.spines.values()):
    s.set_visible(False)
fig.tight_layout()
save(fig, "f18_onehot_vs_embedding.png")

# f19 embedding space (illustrative) -----------------------------------------------
pts = {"king": (6.2, 7.6), "queen": (8.4, 7.4), "man": (6.0, 5.6), "woman": (8.2, 5.4),
       "cat": (1.4, 2.6), "kitten": (1.9, 3.3), "dog": (2.6, 2.2), "puppy": (3.1, 2.9),
       "pizza": (7.0, 1.3), "burger": (7.9, 1.0), "pasta": (7.3, 2.0),
       "river": (1.2, 7.4), "water": (1.5, 6.2), "money": (3.6, 4.7), "loan": (4.2, 5.2)}
fig, ax = plt.subplots(figsize=(10, 6.6))
for w, (x, y) in pts.items():
    ax.plot(x, y, "o", color=INK, ms=7)
    ax.text(x + 0.15, y + 0.12, w, fontsize=12)
for a_, b_ in [("man", "woman"), ("king", "queen")]:
    ax.annotate("", pts[b_], pts[a_], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
ax.text(7.1, 6.5, "same direction:\n'male → female'", fontsize=10, color=ORANGE, ha="center")
ax.plot(2.3, 6.85, "s", color=ORANGE, ms=9); ax.text(2.45, 6.85, "bank (in 'river bank')", fontsize=10.5, color=ORANGE, va="center")
ax.plot(4.4, 4.3, "s", color=ORANGE, ms=9); ax.text(4.55, 4.3, "bank (in 'bank loan')", fontsize=10.5, color=ORANGE, va="center")
ax.text(0.5, 0.3, "Squares: a Transformer gives the same word different vectors in different sentences (contextual embeddings).",
        fontsize=10, color=GREY)
ax.set_xlim(0, 10); ax.set_ylim(0, 8.4); ax.set_xticks([]); ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.add_patch(Rectangle((0, 0), 10, 8.4, fill=False, ec=L3))
save(fig, "f19_embedding_space.png", "Embedding space: similar meanings sit close together (illustrative 2-D view)")

# f20 text → tokens → ids → vectors → model → next token --------------------------------
fig, ax = canvas(14, 6.2, 14, 6.4)
cols = [("text", ["'Unbelievable pizza!'"]),
        ("1. tokens", ["'Un'", "'believ'", "'able'", "' pizza'", "'!'"]),
        ("2. token IDs", ["1844", "31141", "481", "23317", "0"]),
        ("3. vectors", ["[0.1, −0.3, …]", "[0.8, 0.2, …]", "[0.5, 0.9, …]", "[−0.2, 0.4, …]", "[0.0, 0.7, …]"])]
cx = [0.1, 3.0, 5.4, 7.6]
cw = [2.6, 2.1, 1.9, 2.4]
for (title, items), x, w in zip(cols, cx, cw):
    ax.text(x, 5.9, title, fontsize=12, weight="bold")
    for i, it in enumerate(items):
        y = 5.0 - i * 0.82 if len(items) > 1 else 3.4
        box(ax, x, y, w, 0.62, it, fc=L2 if title != "text" else "white", ec=GREY, size=10.5)
for x in [2.75, 5.15, 7.35]:
    arrow(ax, (x, 3.7), (x + 0.22, 3.7))
box(ax, 10.3, 2.2, 1.4, 3.1, "4.\nTrans-\nformer\nlayers", fc=SOFT, ec=ORANGE, weight="bold", size=11)
arrow(ax, (10.05, 3.7), (10.3, 3.7))
arrow(ax, (11.7, 3.7), (12.0, 3.7))
ax.text(12.05, 5.9, "5. next token?", fontsize=12, weight="bold")
for i, (tok, pr) in enumerate([(" with", 0.31), ("!", 0.22), (" is", 0.14), (" and", 0.09), ("all others", 0.24)]):
    y = 5.15 - i * 0.62
    ax.add_patch(Rectangle((12.05, y), pr * 6, 0.42, fc=ORANGE if i == 0 else L3, ec="none"))
    ax.text(12.05 + pr * 6 + 0.08, y + 0.21, f"{tok if tok == 'all others' else repr(tok)} {pr:.2f}", va="center", fontsize=10)
ax.text(0.1, 0.35, "Tokens are word pieces. Token splits and ID numbers here are examples: every model has its own tokenizer.",
        fontsize=10.5, color=GREY)
save(fig, "f20_text_to_tokens.png", "Inside an LLM: from text to a probability for every possible next token")

# f21 temperature (real softmax of toy scores) ----------------------------------------
cands = [" because", "!", " and", " so", " more", " dinosaurs"]
logits = np.array([2.0, 1.6, 1.2, 0.6, 0.2, -2.0])
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, T in zip(axs, [0.2, 1.0, 2.0]):
    pr = np.exp(logits / T) / np.exp(logits / T).sum()
    ax.barh(range(len(cands))[::-1], pr, color=[ORANGE] + [L3] * 5)
    for i, v in enumerate(pr):
        ax.text(v + 0.01, len(cands) - 1 - i, f"{v:.2f}", va="center", fontsize=10)
    ax.set_yticks(range(len(cands))[::-1], [repr(c) for c in cands])
    ax.set_xlim(0, 1.05)
    ax.set_title(f"temperature {T}", fontsize=12, weight="bold")
axs[0].set_xlabel("near-certain: same answer every time")
axs[1].set_xlabel("the model's raw probabilities")
axs[2].set_xlabel("flatter: more variety, more nonsense")
fig.tight_layout()
save(fig, "f21_temperature.png", "Temperature reshapes the next-token odds after 'I love pizza' (toy scores, real softmax)")

# f22 generation loop ----------------------------------------------------------
fig, ax = canvas(12, 4.6, 12, 4.8)
rows = [("I love pizza", " because"), ("I love pizza because", " it"), ("I love pizza because it", " is")]
for i, (ctx, nxt) in enumerate(rows):
    y = 3.7 - i * 1.25
    box(ax, 0.1, y, 4.9, 0.75, ctx, fc=L2, ec=GREY, size=11.5)
    arrow(ax, (5.0, y + 0.37), (5.7, y + 0.37))
    box(ax, 5.7, y, 1.7, 0.75, "LLM", fc=SOFT, ec=ORANGE, weight="bold")
    arrow(ax, (7.4, y + 0.37), (8.1, y + 0.37))
    box(ax, 8.1, y, 1.6, 0.75, repr(nxt), fc="white", ec=ORANGE, weight="bold", size=11.5)
    if i < 2:
        arrow(ax, (8.9, y), (4.0, y - 0.5), color=ORANGE, rad=0.15)
ax.text(10.0, 2.9, "append the new\ntoken and run\nthe model again", fontsize=10.5, color=GREY, va="center")
ax.text(0.1, 0.2, "…until it emits a stop token or hits the max length. One token per step: this is why long answers take longer.",
        fontsize=10.5, color=GREY)
save(fig, "f22_generation_loop.png", "Generation is a loop: predict one token, append it, repeat")
