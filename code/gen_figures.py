"""Generate paper figures from pilot results JSONs. Print-first (light surface),
direct labels on every mark (identity never color-alone), one axis per chart."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GRAY, INK, MUTED = "#2a78d6", "#9a9891", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 8.5, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#d8d7d2", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.dpi": 200,
})

R = json.load(open("results/gym_pilot_results.json"))["results"]

# ---- Fig 2: success vs wasted steps trade-off (closed loop, real chains) ----
POINTS = [  # (key, label, dx, dy, ha) hand-placed to avoid collisions
    ("default_agent (blind retry)", "native agent", 0, -13, "center"),
    ("random_action (same caps)", "random (same caps)", 7, -3, "left"),
    ("fixed_retry_cap (cap=2)", "fixed retry cap", 7, -3, "left"),
    ("always_retry", "always-retry", 7, -3, "left"),
    ("always_switch", "always-switch", 7, -3, "left"),
    ("always_abort", "always-abort", 7, -3, "left"),
    ("paladin_retrieval (frozen)", "PALADIN retrieval", 12, 8, "left"),
    ("rule_orchestrator (2606.01416)", "rule orchestrator", 6, -13, "left"),
    ("controller (ours)", None, 0, 0, "left"),  # handled below
    ("oracle (upper bound)", "failure-class ref.", -2, 6, "right"),
]
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for key, label, dx, dy, ha in POINTS:
    if key == "controller (ours)":
        continue
    m = R[key]
    x, y = m["wasted_steps"], m["success"]
    xerr = [[x - m["wasted_ci"][0]], [m["wasted_ci"][1] - x]]
    yerr = [[y - m["success_ci"][0]], [m["success_ci"][1] - y]]
    oracle = label == "oracle"
    c = INK if oracle else GRAY
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="D" if oracle else "o",
                ms=4.5, color=c, ecolor=c, elinewidth=0.8, capsize=0,
                mfc="white" if oracle else c, mew=1.2, zorder=2)
    ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=7.2, color=MUTED, ha=ha)
# ours: emphasized, labeled with a short leader line to open space
m = R["controller (zero-shot)"]
x, y = m["wasted_steps"], m["success"]
ax.errorbar(x, y, xerr=[[x - m["wasted_ci"][0]], [m["wasted_ci"][1] - x]],
            yerr=[[y - m["success_ci"][0]], [m["success_ci"][1] - y]],
            fmt="o", ms=6.5, color=BLUE, ecolor=BLUE, elinewidth=0.9,
            capsize=0, zorder=3)
ax.annotate("controller (ours)", (x, y), textcoords="offset points",
            xytext=(-14, -26), fontsize=7.2, color=BLUE, fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7,
                            shrinkA=0, shrinkB=3))
ax.set_xlabel("wasted steps per episode  (lower is better)")
ax.set_ylabel("task success rate")
ax.set_xlim(1.4, 8.9)
ax.set_ylim(0.05, 0.72)
ax.grid(True, color="#efeeea", lw=0.6, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/tradeoff.pdf", bbox_inches="tight")
print("wrote figures/tradeoff.pdf")

# ---- Fig 3: offline decision accuracy on real failure logs ----
A = json.load(open("results/phaseA_offline.json"))
ROWS = [
    ("PALADIN keyword retrieval", "PALADIN retrieval (rules)"),
    ("rule orchestrator (2606.01416 port)", "rule orchestrator"),
    ("majority class", "majority class"),
    ("v1: LR word-ngrams+context", "LR: error text + context"),
    ("v2 lr", "LR: + tool features (ours)"),
    ("v2 gbt", "GBT: + tool features"),
    ("v2 mlp", "MLP: + tool features"),
]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
names = [r[1] for r in ROWS]
accs = [A[r[0]]["acc"] for r in ROWS]
colors = [BLUE if "ours" in n else GRAY for n in names]
bars = ax.barh(range(len(names))[::-1], accs, color=colors, height=0.62, zorder=2)
for i, (n, a) in enumerate(zip(names, accs)):
    ax.text(a + 0.008, len(names) - 1 - i, f"{a:.3f}", va="center", fontsize=7,
            color=BLUE if "ours" in n else MUTED,
            fontweight="bold" if "ours" in n else "normal")
ax.set_yticks(range(len(names))[::-1], names, fontsize=7.5)
ax.axvline(0.599, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=3)
ax.text(0.599, len(names) - 0.25, "(text, tool) train-majority\nlookup (.599)",
        fontsize=6.8, color=INK, ha="center", va="bottom")
ax.set_ylim(-0.6, len(names) + 0.9)
ax.set_xlim(0, 0.82)
ax.set_xlabel("agreement with annotated action")
ax.grid(True, axis="x", color="#efeeea", lw=0.6, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(left=False)
fig.tight_layout()
fig.savefig("figures/offline_acc.pdf", bbox_inches="tight")
print("wrote figures/offline_acc.pdf")
