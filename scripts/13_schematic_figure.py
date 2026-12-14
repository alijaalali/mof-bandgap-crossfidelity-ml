import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15.2, 13.6))
ax.set_xlim(-0.4, 15.0)
ax.set_ylim(-0.4, 13.0)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"

PAD = 0.3


def box(xy, w, h, text, fc, ec="black", fontsize=12.5, fontweight="bold",
        textcolor="white", lw=1.8, boxstyle="round,pad=0.3,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.4)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=GRAY, lw=2.3, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=20,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=3, shrinkB=3)
    ax.add_patch(a)


# ---- Row 1: dataset ----
y1 = 11.2
h1 = 1.4
_, _, w1, hh1, cx1, cy1 = box((3.65, y1), 7.7, h1,
    "QMOF four-fidelity subset: 10,718 MOFs\nPBE, HLE17, HSE06*, HSE06 band gaps",
    BLUE, fontsize=14)

# ---- Row 2: two parallel tracks ----
y2 = 9.35
h2b = 1.4
_, _, w2, h2, cx2, cy2 = box((0.4, y2), 6.8, h2b,
    "In-distribution benchmark\n14 regressor families, composition\n+ structural features",
    GRAY2, fontsize=13)
_, _, w3, h3, cx3, cy3 = box((7.8, y2), 6.8, h2b,
    "PBE-anchored cross-fidelity transfer\n(naive reuse, global shift,\ntrained calibration)",
    GRAY2, fontsize=13)

arrow((cx1 - 1.0, cy1 - h1 / 2 - PAD), (cx2, cy2 + h2b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx1 + 1.0, cy1 - h1 / 2 - PAD), (cx3, cy3 + h2b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Row 3: results of each track ----
y3 = 7.1
h3b = 1.5
_, _, w4, h4, cx4, cy4 = box((0.4, y3), 6.8, h3b,
    "Composition carries the signal;\ncalibration cuts zero-PBE error\nroughly in half (0.510$\\to$0.216 eV)",
    GREEN, fontsize=12.5)
_, _, w5, h5, cx5, cy5 = box((7.8, y3), 6.8, h3b,
    "Remaining error concentrates in\nopen-shell 3$d$-TM MOFs: 0.363 vs.\n0.187 eV ($p=6.7\\times10^{-21}$)",
    RED, fontsize=12.5)

arrow((cx2, cy2 - h2b / 2 - PAD), (cx4, cy4 + h3b / 2 + PAD))
arrow((cx3, cy3 - h2b / 2 - PAD), (cx5, cy5 + h3b / 2 + PAD))

# ---- Converge to mechanism box ----
y4 = 4.95
h4b = 1.3
_, _, w6, h6, cx6, cy6 = box((3.3, y4), 8.4, h4b,
    "PBE band gap alone drives the calibrated model's\naccuracy (Sobol $S_1\\approx0.997$); magnetic-moment\ndescriptors flag the open-shell penalty unprompted",
    GOLD, fontsize=12.5)

arrow((cx4, cy4 - h3b / 2 - PAD), (cx6 - 1.4, cy6 + h4b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx5, cy5 - h3b / 2 - PAD), (cx6 + 1.4, cy6 + h4b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Row 5: single- vs mixed-fidelity crossover ----
y5 = 2.8
h5b = 1.3
_, _, w7, h7, cx7, cy7 = box((3.3, y5), 8.4, h5b,
    "Single- vs. mixed-fidelity training crosses over:\nsingle-source wins in the realistic 20–100-label regime",
    GRAY, fontsize=13)

arrow((cx6, cy6 - h4b / 2 - PAD), (cx7, cy7 + h5b / 2 + PAD))

# ---- Bottom row: three corroborating-robustness-check boxes ----
y6 = 0.3
h6b = 1.6
_, _, w8, h8, cx8, cy8 = box((0.2, y6), 4.7, h6b,
    "Leave-one-metal-out\nextrapolation confirms the\nsame failure independently",
    DARKBLUE, fontsize=12)
_, _, w9, h9, cx9, cy9 = box((5.15, y6), 4.7, h6b,
    "Multi-task training finds\nno exploitable cross-fidelity\nsignal to share",
    DARKBLUE, fontsize=12)
_, _, w10, h10, cx10, cy10 = box((10.1, y6), 4.7, h6b,
    "Removing influential training\npoints leaves the open-shell\ngap essentially unchanged",
    DARKBLUE, fontsize=12)

arrow((cx7 - 2.2, cy7 - h5b / 2 - PAD), (cx8, cy8 + h6b / 2 + PAD), connectionstyle="arc3,rad=0.12")
arrow((cx7, cy7 - h5b / 2 - PAD), (cx9, cy9 + h6b / 2 + PAD))
arrow((cx7 + 2.2, cy7 - h5b / 2 - PAD), (cx10, cy10 + h6b / 2 + PAD), connectionstyle="arc3,rad=-0.12")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=300, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
