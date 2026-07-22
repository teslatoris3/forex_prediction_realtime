"""
generates the schematic/illustrative README images - not real backtest output,
just diagrams of the pipeline shape and feature families.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import io

DARK = "#15161a"
GOLD = "#d4af37"
GOLD_DIM = "#c9a227"
INK = "#e8e6df"
MUTED = "#8b8d95"
BLUE = "#3987e5"
ORANGE = "#d95926"
AQUA = "#199e70"

plt.rcParams["font.family"] = "DejaVu Sans"


def new_fig(w=9, h=5.5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=180)
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, color=INK, sub=None):
    b = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4, edgecolor=color, facecolor="#1d1e24",
    )
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2 + (0.14 if sub else 0), label,
            ha="center", va="center", color=INK, fontsize=11, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.22, sub,
                ha="center", va="center", color=MUTED, fontsize=8.5)


def arrow(ax, p0, p1, color=GOLD_DIM):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14,
                         linewidth=1.6, color=color)
    ax.add_patch(a)


# 1. pipeline architecture diagram
fig, ax = new_fig()
ax.text(5, 5.6, "data pipeline (schematic)", ha="center", color=GOLD, fontsize=14, fontweight="bold")

box(ax, 0.2, 3.9, 1.75, 0.9, "Dukascopy", color=BLUE, sub="M1 tick history")
box(ax, 0.2, 2.6, 1.75, 0.9, "MetaTrader", color=ORANGE, sub="live M5 candles")
box(ax, 2.35, 3.25, 1.75, 0.9, "stage one", color=INK, sub="merge + ffill")
box(ax, 4.5, 3.25, 2.55, 0.9, "feature families", color=AQUA, sub="RSI / EMA / SMA / ATR")
box(ax, 7.45, 3.25, 2.35, 0.9, "dataset", color=GOLD, sub="parquet, 1 row/candle")

arrow(ax, (1.95, 4.35), (2.35, 3.85))
arrow(ax, (1.95, 3.05), (2.35, 3.55))
arrow(ax, (4.1, 3.7), (4.5, 3.7))
arrow(ax, (7.05, 3.7), (7.45, 3.7))

ax.text(5, 1.6,
        "stage-one asserts: no gaps, OHLC ordering holds, |return| < 20%",
        ha="center", color=MUTED, fontsize=9, style="italic")
ax.text(5, 0.9,
        "illustrative diagram - not a benchmark, no real numbers implied",
        ha="center", color=MUTED, fontsize=8)
fig.savefig("assets/diagram_pipeline.png", facecolor=DARK)
plt.close(fig)


# 2. feature-family map (what's real vs stubbed in this public snapshot)
fig, ax = new_fig()
ax.text(5, 5.6, "feature families in this snapshot", ha="center", color=GOLD, fontsize=14, fontweight="bold")

families = [
    ("fe_cndl", "candle features", True),
    ("fe_RSI", "RSI", "partial"),
    ("fe_EMA", "EMA", True),
    ("fe_SMA", "SMA", "partial"),
    ("fe_ATR", "ATR", "partial"),
    ("fe_RSTD", "return stdev", "partial"),
    ("fe_ratio", "cross-feature ratios", True),
    ("fe_cndl_shift", "shifted candles", True),
    ("fe_WIN", "windowed agg", True),
]

cols = 3
for i, (name, label, status) in enumerate(families):
    r, c = divmod(i, cols)
    x = 0.6 + c * 3.0
    y = 4.3 - r * 1.5
    color = AQUA if status is True else GOLD_DIM
    box(ax, x, y, 2.5, 1.05, label, color=color, sub=name)
    tag = "implemented" if status is True else "normalize=True branch stubbed"
    ax.text(x + 1.25, y - 0.22, tag, ha="center", color=MUTED, fontsize=7.5)

ax.text(5, 0.3,
        "aqua = fully implemented here  |  gold = original author's public snapshot leaves part of it as \"...\"",
        ha="center", color=MUTED, fontsize=8.5)
fig.savefig("assets/diagram_feature_families.png", facecolor=DARK)
plt.close(fig)


# 3. cross-validation / walk-forward split schematic
fig, ax = new_fig()
ax.text(5, 5.6, "walk-forward CV shape (schematic)", ha="center", color=GOLD, fontsize=14, fontweight="bold")

n_folds = 4
bar_h = 0.5
gap = 0.35
total_h = n_folds * (bar_h + gap)
y0 = 4.6
for k in range(n_folds):
    y = y0 - k * (bar_h + gap)
    train_w = 4.5 + k * 0.4
    ax.add_patch(plt.Rectangle((0.4, y), train_w, bar_h, color=BLUE, alpha=0.85))
    ax.add_patch(plt.Rectangle((0.4 + train_w + 0.15, y), 0.5, bar_h, color=MUTED, alpha=0.6))
    ax.add_patch(plt.Rectangle((0.4 + train_w + 0.75, y), 0.9, bar_h, color=ORANGE, alpha=0.9))
    ax.text(9.1, y + bar_h / 2, f"fold {k}", va="center", color=INK, fontsize=9)

ax.add_patch(plt.Rectangle((0.4, 0.55), 0.35, 0.28, color=BLUE))
ax.text(0.85, 0.69, "train", va="center", color=INK, fontsize=9)
ax.add_patch(plt.Rectangle((2.0, 0.55), 0.35, 0.28, color=MUTED))
ax.text(2.45, 0.69, "purge gap", va="center", color=INK, fontsize=9)
ax.add_patch(plt.Rectangle((4.0, 0.55), 0.35, 0.28, color=ORANGE))
ax.text(4.45, 0.69, "valid / test", va="center", color=INK, fontsize=9)

ax.text(5, 0.15, "expanding-window TimeSeriesSplit with an embargo gap between train and test",
        ha="center", color=MUTED, fontsize=8, style="italic")
fig.savefig("assets/diagram_cv_folds.png", facecolor=DARK)
plt.close(fig)

print("wrote assets/diagram_pipeline.png, diagram_feature_families.png, diagram_cv_folds.png")


# --- motion graphic: looping GIF, gold sweep across the pipeline diagram ---
frames = []
n_frames = 36
stage_xs = [1.3, 4.0, 6.75, 8.85]

for f in range(n_frames):
    fig, ax = new_fig(w=9, h=4.2)
    ax.set_ylim(0, 4.5)
    t = f / n_frames

    box(ax, 0.3, 2.2, 1.6, 0.9, "raw", color=BLUE)
    box(ax, 2.5, 2.2, 2.6, 0.9, "stage one", color=INK)
    box(ax, 5.6, 2.2, 2.4, 0.9, "features", color=AQUA)
    box(ax, 8.4, 2.2, 1.35, 0.9, "model", color=GOLD)

    arrow(ax, (1.9, 2.65), (2.5, 2.65), color="#3a3b42")
    arrow(ax, (5.1, 2.65), (5.6, 2.65), color="#3a3b42")
    arrow(ax, (8.0, 2.65), (8.4, 2.65), color="#3a3b42")

    sweep_x = 0.3 + t * 9.4
    ax.plot([sweep_x, sweep_x], [1.9, 3.4], color=GOLD, linewidth=2.5, alpha=0.9)
    glow = plt.Circle((sweep_x, 2.65), 0.22, color=GOLD, alpha=0.35)
    ax.add_patch(glow)

    ax.text(5, 3.9, "forex_prediction_realtime", ha="center", color=GOLD,
            fontsize=13, fontweight="bold")
    ax.text(5, 0.5, "illustrative pipeline sweep - not live data", ha="center",
            color=MUTED, fontsize=8, style="italic")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=DARK)
    plt.close(fig)
    buf.seek(0)
    frames.append(Image.open(buf).convert("RGB"))

frames[0].save(
    "assets/motion_pipeline_sweep.gif",
    save_all=True,
    append_images=frames[1:],
    duration=45,
    loop=0,
)
print("wrote assets/motion_pipeline_sweep.gif")
