"""Regenerate the figures and numbers used in the paper and slides.

Run from the project root:  .venv/bin/python paper/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fcm_model as m  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
GREEN, RED, GREY = "#0b5345", "#c0392b", "#7f8c8d"

W = m.default_matrix()
reports = {r["name"]: r["terms"] for r in m.EXAMPLE_REPORTS}
numbers = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. FCM graph ------------------------------------------------------------------
pos = {"Deterioration": (0.0, 1.35), "Severity": (0.0, 0.6), "Population_Exposure": (0.0, -0.2),
       "Service_Disruption": (1.1, 1.05), "Safety_Risk": (1.1, 0.2), "Residual_Public_Impact": (2.2, 0.6),
       "Workaround_Availability": (2.2, -0.35), "Response_Urgency": (3.2, 0.95)}
short = {"Severity": "Severity", "Deterioration": "Deterioration", "Population_Exposure": "Population\nexposure",
         "Workaround_Availability": "Workaround\navailability", "Safety_Risk": "Safety\nrisk",
         "Service_Disruption": "Service\ndisruption", "Residual_Public_Impact": "Residual\npublic impact",
         "Response_Urgency": "Response\nurgency"}
RAD = {("Safety_Risk", "Service_Disruption"): -0.3, ("Service_Disruption", "Safety_Risk"): -0.3,
       ("Deterioration", "Response_Urgency"): -0.3, ("Deterioration", "Residual_Public_Impact"): -0.35,
       ("Safety_Risk", "Response_Urgency"): 0.3, ("Population_Exposure", "Residual_Public_Impact"): 0.3}
LBL_T = {("Deterioration", "Response_Urgency"): 0.5, ("Deterioration", "Residual_Public_Impact"): 0.7,
         ("Safety_Risk", "Response_Urgency"): 0.6, ("Population_Exposure", "Residual_Public_Impact"): 0.6,
         ("Service_Disruption", "Residual_Public_Impact"): 0.4}
fig, ax = plt.subplots(figsize=(9, 5))
for s in m.CONCEPTS:
    for t in m.CONCEPTS:
        w = W.loc[s, t]
        if not w:
            continue
        (x1, y1), (x2, y2) = pos[s], pos[t]
        rad = RAD.get((s, t), 0.0)
        col = GREEN if w > 0 else RED
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6 + 2.5 * abs(w), alpha=0.85,
                                    shrinkA=30, shrinkB=30, connectionstyle=f"arc3,rad={rad}"))
        cx, cy = (x1 + x2) / 2 + rad * (y2 - y1), (y1 + y2) / 2 - rad * (x2 - x1)
        tt = LBL_T.get((s, t), 0.5)
        lx = (1 - tt) ** 2 * x1 + 2 * tt * (1 - tt) * cx + tt ** 2 * x2
        ly = (1 - tt) ** 2 * y1 + 2 * tt * (1 - tt) * cy + tt ** 2 * y2
        ax.text(lx, ly, f"{w:+.2f}", fontsize=8, ha="center", va="center", color=col,
                bbox=dict(fc="white", ec="none", pad=0.4))
for c, (x, y) in pos.items():
    kind = "input" if c in m.INPUTS else ("output" if c == m.OUTPUT else "inner")
    fc = {"input": "#e8f3ef", "inner": "white", "output": GREEN}[kind]
    ax.text(x, y, short[c], ha="center", va="center", fontsize=9.5, color="white" if kind == "output" else "black",
            bbox=dict(boxstyle="round,pad=0.5" if kind != "inner" else "ellipse,pad=0.35", fc=fc, ec=GREEN, lw=1.2))
ax.set_xlim(-0.4, 3.6); ax.set_ylim(-0.65, 1.9); ax.axis("off")
save(fig, "fcm_graph")

# 2. Linguistic terms -------------------------------------------------------------
x = np.linspace(0, 1, 401)


def tri(x, a, b, c):
    left = np.ones_like(x) if b == a else (x - a) / (b - a)
    right = np.ones_like(x) if c == b else (c - x) / (c - b)
    y = np.clip(np.minimum(left, right), 0, 1)
    y[(x < a) | (x > c)] = 0
    return y


fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for name, t in m.INPUT_TERMS.items():
    axes[0].plot(x, tri(x, *t), label=name.replace("_", " "))
axes[0].set_title("Input terms (5)"); axes[0].set_xlabel("activation"); axes[0].set_ylabel("membership")
axes[0].legend(fontsize=7, ncol=2, frameon=False)
terms = [(n, v) for n, v in m.WEIGHT_TERMS.items() if n != "none"]
axes[1].hlines(0, 0, 1, color=GREY, lw=1)
for k, (name, v) in enumerate(terms):
    axes[1].plot(v, 0, "o", color=GREEN, ms=7)
    up = 1 if k % 2 == 0 else -1
    axes[1].annotate(f"{name.replace('_', ' ')}\n{v:.2f}", (v, 0), xytext=(0, 18 * up), textcoords="offset points",
                     ha="center", va="bottom" if up > 0 else "top", fontsize=7)
axes[1].set_ylim(-1, 1); axes[1].set_yticks([]); axes[1].spines["left"].set_visible(False)
axes[1].set_title("Causal-strength terms (7): one value each"); axes[1].set_xlabel("|weight|")
save(fig, "linguistic_terms")

# 3. Ranking --------------------------------------------------------------------
res = {k: m.assess(t, W) for k, t in reports.items()}
order = sorted(res, key=lambda k: res[k]["score"])
fig, ax = plt.subplots(figsize=(8, 3.2))
yy = np.arange(len(order))
sc = np.array([100 * res[k]["score"] for k in order])
lo = np.array([100 * res[k]["low"] for k in order]); hi = np.array([100 * res[k]["high"] for k in order])
ax.barh(yy, sc, color=GREEN, alpha=0.85)
ax.errorbar(sc, yy, xerr=[sc - lo, hi - sc], fmt="none", ecolor="black", capsize=3, lw=1)
for i, v in enumerate(sc):
    ax.text(2, i, f"{v:.0f}", va="center", color="white", fontsize=9, fontweight="bold")
ax.set_yticks(yy); ax.set_yticklabels(order); ax.set_xlim(0, 100)
ax.set_xlabel("Priority score (bar) and plausible range from fuzzy inputs (whiskers)")
ax.grid(axis="x", alpha=0.3)
save(fig, "ranking")
numbers["ranking"] = [{"report": k, "score": round(100 * res[k]["score"], 1),
                       "low": round(100 * res[k]["low"], 1), "high": round(100 * res[k]["high"], 1),
                       "level": res[k]["label"], "iterations": res[k]["iterations"]}
                      for k in reversed(order)]

# 4. v1 vs v2 discrimination -----------------------------------------------------
def v1_run(state, gain=3.0, damping=0.6, iters=200):
    xx = np.array([state[c] for c in m.CONCEPTS]); fixed = [3, 5]; x0 = xx.copy(); M = W.to_numpy()
    for _ in range(iters):
        n = damping * xx + (1 - damping) / (1 + np.exp(-gain * (xx @ M - 0.5)))
        n[fixed] = x0[fixed]
        if np.abs(n - xx).max() < 1e-4:
            break
        xx = n
    return xx[m.CONCEPTS.index(m.OUTPUT)]


levels = np.linspace(0.05, 0.95, 10)
v1, v2 = [], []
for lv in levels:
    st = {c: lv for c in m.CONCEPTS}
    st["Population_Exposure"] = st["Workaround_Availability"] = 0.5
    v1.append(v1_run(st))
    v2.append(m.priority({c: st[c] for c in m.INPUTS}, W))
fig, ax = plt.subplots(figsize=(5.2, 3))
ax.plot(levels, np.array(v1) * 100, "o-", color=GREY, label="v1 (mid-term)")
ax.plot(levels, np.array(v2) * 100, "o-", color=GREEN, label="v2 (final)")
ax.set_xlabel("Severity = Deterioration (other inputs at 0.5)")
ax.set_ylabel("Priority score"); ax.set_ylim(0, 100); ax.legend(frameon=False); ax.grid(alpha=0.3)
save(fig, "v1_vs_v2")
numbers["v1_range"] = [round(100 * min(v1), 1), round(100 * max(v1), 1)]
numbers["v2_range"] = [round(100 * min(v2), 1), round(100 * max(v2), 1)]
worst = dict(Severity="very_high", Deterioration="very_high", Population_Exposure="very_high", Workaround_Availability="very_low")
best = dict(Severity="very_low", Deterioration="very_low", Population_Exposure="very_low", Workaround_Availability="very_high")
numbers["extremes"] = [round(100 * m.assess(worst, W)["score"], 1), round(100 * m.assess(best, W)["score"], 1)]

# 5. Sensitivity -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3))
numbers["sensitivity"] = {}
for noise, col in [(0.10, GREEN), (0.20, "#e67e22")]:
    rb = m.robustness(reports, W, noise=noise, n=500, seed=1)
    ax.hist(rb["spearman"], bins=np.linspace(0.6, 1.0, 21), alpha=0.6, color=col, label=f"±{noise:.2f}")
    numbers["sensitivity"][f"{noise:.2f}"] = {
        "mean_rho": round(float(rb["spearman"].mean()), 3), "min_rho": round(float(rb["spearman"].min()), 3),
        "identical_share": round(float(np.mean(rb["spearman"] > 0.9999)), 3),
        "same_rank_share": {k: round(float(v), 3) for k, v in rb["same_rank_share"].items()}}
ax.set_xlabel("Spearman ρ vs. base ranking"); ax.set_ylabel("runs (of 500)")
ax.legend(title="weight noise", frameon=False); ax.grid(alpha=0.3)
save(fig, "sensitivity")

# 6. Location effect: same defect, different places --------------------------------
base = dict(Severity="medium", Deterioration="medium", Workaround_Availability="low")
numbers["location_effect"] = {lv: round(100 * m.assess({**base, "Population_Exposure": lv}, W)["score"], 1)
                              for lv in m.INPUT_TERM_NAMES}
# worked example
t = reports["Blocked sidewalk near school, Länggasse"]
a = m.assess(t, W)
numbers["worked_example"] = {"final": {k: round(float(v), 2) for k, v in a["final"].items()},
                             "effects": {k: round(float(v) * 100, 1) for k, v in m.input_effects(t, W).items()},
                             "iterations": a["iterations"]}
numbers["edges"] = m.aggregate_weights(m.load_elicitation())[["source", "target", "weight"]].to_dict("records")

(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in numbers.items() if k != "edges"}, indent=1, ensure_ascii=False))
