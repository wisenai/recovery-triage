"""Overview mini-panels for Figure 1: the replay-vs-live reversal at a glance.
Serif fonts to match body; direct labels; no chart junk."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GRAY, INK, MUTED = "#2a78d6", "#b7b5ae", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 9, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "axes.edgecolor": "#d8d7d2", "figure.dpi": 200,
})

def panel(fname, title, rows, xlabel, best_idx, xmax, fmt="{:.3f}"):
    fig, ax = plt.subplots(figsize=(2.35, 1.62))
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    y = range(len(rows))[::-1]
    ax.barh(y, vals, color=colors, height=0.58, zorder=2)
    for yi, (n, v, c) in zip(y, rows):
        emph = c != GRAY
        ax.text(v + xmax*0.02, yi, fmt.format(v), va="center", fontsize=8,
                color=INK if emph else MUTED,
                fontweight="bold" if emph else "normal")
    ax.set_yticks(list(y), names, fontsize=8.5)
    ax.set_xlim(0, xmax)
    ax.set_xticks([])
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_title(title, fontsize=9.5, pad=4)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(fname, bbox_inches="tight")
    print("wrote", fname)

# (b) replay: recovery regret, lower better — controller best
panel("figures/overview_replay.pdf",
      "scripted replay:\ntriage wins",
      [("native", .168, GRAY),
       ("rules", .065, GRAY),
       ("controller", .034, BLUE)],
      "recovery regret (lower better)", 2, 0.21)

# (c) live: success, higher better — native best; defer shows mechanism
panel("figures/overview_live.pdf",
      "live agents:\nnative wins",
      [("native", .295, INK),
       ("controller", .100, BLUE),
       ("ctrl., no abort", .232, "#7fa8dd")],
      "task success (higher better)", 0, 0.40)
