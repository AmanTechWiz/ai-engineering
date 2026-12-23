"""Draws the network figures for notes/01-neural-networks.md. Run: python notes/assets/01/make_figures.py"""
import importlib, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(OUT, "../../../experiments"))
nn = importlib.import_module("01_neural_network_from_scratch")
INK, OR, BLUE, GREY = "#141517", "#ff4f00", "#2563eb", "#6b7079"
CM = LinearSegmentedColormap.from_list("c", ["#bcd0fb", "#ffffff", "#ffc4a8"])
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dots(ax, X, y, s=170):
    y = np.asarray(y).ravel()
    ax.scatter(*X[y == 1].T, s=s, c=OR, edgecolor="white", label="answer 1", zorder=3)
    ax.scatter(*X[y == 0].T, s=s, c=BLUE, marker="s", edgecolor="white", label="answer 0", zorder=3)


# 1. gates
G = nn.XOR_X
fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
t = np.linspace(-.5, 1.5, 5)
for ax, name, y, c in zip(axs, ["AND: one line works", "OR: one line works", "XOR: no single line works"],
                          [[0, 0, 0, 1], [0, 1, 1, 1], [0, 1, 1, 0]], [1.5, .5, None]):
    dots(ax, G, y)
    if c:
        ax.plot(t, c - t, color=INK, lw=2.5)
    else:
        for k in (.5, 1.5):
            ax.plot(t, k - t, color=GREY, lw=2, ls="--")
        ax.text(.5, .5, "needs\ntwo lines", ha="center", va="center", color=GREY)
    ax.set(xlim=(-.4, 1.4), ylim=(-.4, 1.4), xticks=[0, 1], yticks=[0, 1], xlabel="x1", ylabel="x2")
    ax.set_title(name, loc="left", weight="bold")
axs[0].legend(loc="upper left", fontsize=10)
fig.tight_layout(); save(fig, "g1_gates.png")

# 2. hidden layer re-draws XOR
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
dots(axs[0], G, nn.XOR_Y)
for p in G:
    axs[0].annotate(f"({p[0]:.0f},{p[1]:.0f})", p, xytext=(12, 10), textcoords="offset points")
axs[0].set_title("Before: x1, x2 (cannot split with one line)", loc="left", weight="bold")
axs[0].set(xlabel="x1", ylabel="x2")
H = np.c_[(G.sum(1) - .5 >= 0), (-G.sum(1) + 1.5 >= 0)].astype(float)
dots(axs[1], H, nn.XOR_Y)
axs[1].plot(t, 1.5 - t, color=INK, lw=2.5)
axs[1].annotate("(0,0)", (0, 1), xytext=(12, 10), textcoords="offset points")
axs[1].annotate("(0,1) and (1,0)\nland together", (1, 1), xytext=(-20, 14), textcoords="offset points", ha="center")
axs[1].annotate("(1,1)", (1, 0), xytext=(12, 10), textcoords="offset points")
axs[1].set_title("After the hidden layer: one line is enough", loc="left", weight="bold")
axs[1].set(xlabel="hidden neuron 1 (OR)", ylabel="hidden neuron 2 (NAND)")
for ax in axs:
    ax.set(xlim=(-.4, 1.5), ylim=(-.4, 1.5), xticks=[0, 1], yticks=[0, 1])
fig.tight_layout(); save(fig, "g2_xor_hidden.png")

# 3. worked example, numbers computed here
x = np.array([1., 2.]); W = np.array([[.5, .5], [1., -1.]]); v = np.array([2., 1.]); b2 = -1.; lr = .5
sig = lambda z: 1 / (1 + np.exp(-z))
z = W @ x; h = np.maximum(0, z); p = sig(v @ h + b2); blame = p - 1
dv = blame * h; dh = blame * v * (z > 0); dW = np.outer(dh, x)
W2, bh, v2, c2 = W - lr * dW, -lr * dh, v - lr * dv, b2 - lr * blame
p2 = sig(v2 @ np.maximum(0, W2 @ x + bh) + c2)
print(f"h={h} p={p:.4f} loss={-np.log(p):.4f} blame={blame:.4f} dv={dv.round(4)} dh={dh.round(4)} dW={dW.round(4).tolist()}")
print(f"new W={W2.round(3).tolist()} bh={bh.round(3)} v={v2.round(3)} b={c2:.3f} -> p={p2:.4f} loss={-np.log(p2):.4f}")
fig, ax = plt.subplots(figsize=(12, 5.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.4); ax.axis("off")
P = {"x1": (1, 4), "x2": (1, 1.4), "h1": (5, 4), "h2": (5, 1.4), "o": (9, 2.7)}
for a, b, lab, f, on in [("x1", "h1", "0.5", .5, 1), ("x2", "h1", "0.5", .25, 1), ("x1", "h2", "1", .25, 0), ("x2", "h2", "−1", .5, 0), ("h1", "o", "2", .5, 1), ("h2", "o", "1", .5, 0)]:
    A, B = np.array(P[a]), np.array(P[b]); d = (B - A) / np.linalg.norm(B - A)
    ax.add_patch(FancyArrowPatch(A + d * .55, B - d * .6, arrowstyle="-|>", mutation_scale=15, lw=2, color=OR if on else "#b9bdc4"))
    m = A + (B - A) * f; ax.text(m[0], m[1] + .18, lab, ha="center", weight="bold", color=INK, bbox=dict(fc="white", ec="none", pad=1))
for k, s, fc in [("x1", "1", "#e9eaec"), ("x2", "2", "#e9eaec"), ("h1", "1.5", "#ffe3d6"), ("h2", "0", "#e9eaec"), ("o", f"{p:.2f}", "#ffe3d6")]:
    ax.add_patch(Circle(P[k], .52, fc=fc, ec=INK, lw=1.5)); ax.text(*P[k], s, ha="center", va="center", fontsize=15, weight="bold")
for k, s, dy in [("x1", "x1", .75), ("x2", "x2", -.95), ("h1", "z = 1.5, ReLU keeps it", .75), ("h2", "z = −1, ReLU makes it 0 (neuron is off)", -.95), ("o", "bias −1: z = 2, sigmoid → 0.88", .8)]:
    ax.text(P[k][0], P[k][1] + dy, s, ha="center", color=GREY)
ax.text(10, 2.7, "target 1\nloss 0.13", va="center", weight="bold")
save(fig, "g3_worked_example.png")

# 4-6. real training runs on the circle
X, y = nn.make_circle(); a = (X[:240], y[:240], X[240:], y[240:])
gx, gy = np.meshgrid(np.linspace(-1, 1, 160), np.linspace(-1, 1, 160)); grid = np.c_[gx.ravel(), gy.ravel()]


def region(ax, net, title):
    ax.contourf(gx, gy, net.forward(grid).reshape(gx.shape), levels=np.linspace(0, 1, 21), cmap=CM)
    ax.contour(gx, gy, net.forward(grid).reshape(gx.shape), levels=[.5], colors=INK, linewidths=2)
    dots(ax, a[0], a[1], 16); ax.set_title(title, loc="left", weight="bold", fontsize=12); ax.set(xticks=[], yticks=[], aspect="equal")


net = nn.Network(2, 8); hist, saved = nn.train(net, *a, snapshots=(0, 100, 500, 3000))
fig, axs = plt.subplots(1, 4, figsize=(15, 4.1))
for ax, e in zip(axs, (0, 100, 500, 3000)):
    m = nn.Network(2, 8); m.W1, m.b1, m.W2, m.b2 = saved[e]; region(ax, m, f"epoch {e}: train loss {hist[e][0]:.2f}")
fig.tight_layout(); save(fig, "g4_training.png")
fig, ax = plt.subplots(figsize=(10, 4.4)); hh = np.array(hist)
ax.plot(hh[:, 0], color=INK, lw=2.5, label="training loss"); ax.plot(hh[:, 1], color=OR, lw=2.5, label="validation loss")
ax.set(xlabel="epoch", ylabel="loss (cross-entropy)", ylim=(0, .72)); ax.legend(frameon=False); save(fig, "g5_loss.png")
fig, axs = plt.subplots(1, 4, figsize=(15, 4.1))
for ax, (n, act) in zip(axs, [(8, "none"), (2, "relu"), (8, "relu"), (32, "relu")]):
    m = nn.Network(2, n, act); nn.train(m, *a)
    region(ax, m, f"{n} neurons, {'no activation' if act == 'none' else 'ReLU'}\nvalidation {nn.accuracy(m, a[2], a[3]):.0%}")
fig.tight_layout(); save(fig, "g6_hidden_size.png")
