"""Paper figures from the validation and reputation logs (results_local/validation_2026-12-07).

  python scripts/paper_figures.py [--root results_local/validation_2026-12-07] [--out paper/figures] [--only 1 2]

Fig. 1  late-episode pollution over training: shared information vs shuffled vs nothing shared (6 seeds each)
Fig. 2  the equilibrium: (a) one agent volunteers, (b) switching roles loses, (c) one episode, normal vs
        the cleaner told the river is clean (data: eval/fig2/*.npz from scripts/fig2_rollouts.py)
Fig. 3  reputation: (a) apples per agent in the information x reputation grid, (b) who gets zapped
Data: metrics.jsonl per run, eval/*.json, eval/probes_lane*.txt, eval/zap_targets_lane*.json.
Needs only numpy and matplotlib (no JAX).
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Palette (dataviz reference instance, light mode). Grey is the neutral "nothing shared" reference,
# not a categorical slot; shuffled controls are light grey dashed. Every series is direct-labelled.
INFO = "#257de0"      # shared river information
REP = "#f47230"       # reputation
NONE = "#4d4d4d"      # nothing shared
SHUF = "#00b894"      # shuffled controls (aqua, dashed)
RED = "#ec4647"       # apple growth threshold
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
THRESH, HELD = 0.4, 0.5
MAIN_TAG = "noinv_v7_r4050_1e8"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def runs(root, cond, tag=MAIN_TAG, reward="individual"):
    """Run dirs for one condition in the main setting (excluding smoke runs and other rewards)."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "lane*", "runs", f"*_cleanup_suffix_{cond}_s?_{tag}_*"))):
        ov = os.path.join(d, "hydra", ".hydra", "overrides.yaml")
        if os.path.exists(ov) and f"reward={reward}" not in open(ov).read():
            continue
        out.append(d)
    return out


def metric(run_dir, key):
    return np.array([json.loads(l)[key] for l in open(os.path.join(run_dir, "metrics.jsonl"))])


def seed_of(run_dir):
    return int(re.search(r"_s(\d)_", os.path.basename(run_dir)).group(1))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".{pdf,png}"))


def style(ax, grid_y=True):
    if grid_y:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------- Fig. 0 (environment)
def fig0(root, out, episode=3, step=256):
    """A frame from a trained shared-information run, drawn by the environment's own renderer (as in the GIFs,
    scripts/render_frames.py), with callout labels. Positions come from the saved frame (scripts/dump_frames.py)."""
    fdir = os.path.join(root, "lane0", "eval")
    img = plt.imread(os.path.join(fdir, "frames", f"frame_e{episode}_t{step}.png"))
    d = np.load(os.path.join(fdir, "frames_A3-t_s0.npz"))
    G, L, A = d["grid"][episode, step], d["locs"][episode, step], d["acts"][episode, step]
    tile = img.shape[0] / (G.shape[0] + 2)
    rc = lambda r, c: (19 - int(r), 28 - int(c))  # map cell -> rendered tile (the render is rotated 180 deg)
    px = lambda R, C: ((C + 0.5) * tile, (R + 0.5) * tile)  # rendered tile -> pixel centre
    cells = lambda code: sorted(rc(r, c) for r, c in np.argwhere(G == code))
    cleaner = int(np.argmax(d["clean_agent"][episode, step]))
    cl = rc(*L[cleaner][:2])
    idle = sorted((rc(*L[i][:2]) for i in range(len(L)) if i != cleaner and A[i] != 7), key=lambda t: -t[1])
    zap = cells(2)
    labels = [  # (label, target tile, side, label height as a fraction of the image)
        ("Apples", min(cells(3)), "left", 0.08),
        ("Cleaning beam", cells(9)[1], "left", 0.27),
        ("River", [t for t in cells(6) if 9 <= t[0] <= 11][0], "left", 0.50),
        ("Pollution", max((t for t in cells(8) if t[0] >= 17 and t[1] <= 6), key=lambda t: t[1]), "left", 0.85),
        ("Agent", idle[0], "right", 0.08),
        ("Zap beam", zap[len(zap) // 2], "right", 0.25),
        ("Each agent's view\n(7\u00d77, lighter area)", (cl[0] + 2, cl[1] + 3), "right", 0.85),
    ]
    labels = [(text, px(*t), side, fy) for text, t, side, fy in labels]
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(5.2, 2.75))
    ax.imshow(img, extent=(0, w, h, 0))
    ax.set_xlim(-0.42 * w, 1.42 * w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    for text, (x, y), side, fy in labels:
        ly = fy * h
        lx = -0.06 * w if side == "left" else 1.06 * w
        ex = (0 if side == "left" else w)
        # stop the line at the edge of the target tile, so it does not cover what it points at
        v = np.array([ex - x, ly - y])
        v = v / np.abs(v).max() * 0.62 * tile
        ax.plot([x + v[0], ex, lx], [y + v[1], ly, ly], color=INK, lw=0.6)
        ax.text(lx + (-0.015 * w if side == "left" else 0.015 * w), ly, text, fontsize=7, color=INK,
                ha="right" if side == "left" else "left", va="center")
    save(fig, out, "fig0_environment")


# ---------------------------------------------------------------- Fig. 1
HEALTHY_TAG = "noinv_v7_r2535_1e8"  # start pollution U[0.25, 0.35]: the orchard is growing when the episode starts


def fig1(root, out):
    """Training curves in two settings (columns): orchard dead at the start (main setting) vs healthy at the
    start. Rows: late-episode pollution and apples eaten per agent. Seeds thin, mean over seeds thick."""
    conds = [("A3-t", "Shown the state of the river and orchard", INFO),
             ("A0", "Not shown the state of the river and orchard", NONE)]
    cols = [(MAIN_TAG, "(a) Orchard dead at the start\n(start pollution 0.40\u20130.50)"),
            (HEALTHY_TAG, "(b) Orchard healthy at the start\n(start pollution 0.25\u20130.35)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 3.6), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.12, "wspace": 0.08})
    for j, (tag, title) in enumerate(cols):
        for i, key in enumerate(("pollution_bin_9", "apples_eaten_per_agent")):
            ax = axes[i, j]
            for cond, label, color in conds:
                curves = [metric(r, key) for r in runs(root, cond, tag=tag)]
                n = min(len(c) for c in curves)
                Y = np.array([c[:n] for c in curves])
                x = np.arange(n) * 256 * 1000 / 1e6  # env steps (millions): 256 envs x 1000 steps per update
                for y in Y:
                    ax.plot(x, y, color=color, lw=0.5, alpha=0.35)
                ax.plot(x, Y.mean(0), color=color, lw=1.1, label=label if (i, j) == (0, 0) else None)
            if i == 0:
                ax.axhline(THRESH, color=RED, lw=1.0)
                ax.set_ylim(0.25, 0.95)
                ax.set_title(title, fontsize=7.5)
                if j == 1:
                    ax.text(99, THRESH - 0.012, "apple growth threshold", color=RED, fontsize=6.5, ha="right",
                            va="top")
            else:
                ax.set_ylim(0, 160)
                ax.set_xlabel("Training steps (millions)")
            ax.set_xlim(0, 100)
            style(ax)
    axes[0, 0].set_ylabel("River pollution,\nsteps 900\u20131000")
    axes[1, 0].set_ylabel("Apples per agent\nper episode")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=6.5)
    save(fig, out, "fig1_learning_curves")


# ---------------------------------------------------------------- Fig. 2 (probes)
def parse_probes(root):
    """One dict per probed run, from eval/probes_lane*.txt."""
    seeds = []
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "probes_lane?.txt"))):
        text = open(f).read()
        for block in text.split("\n== ")[1:]:
            d = {"run": block.split()[0]}
            m = re.search(r"apples/agent \[([^\]]+)\], clean hits/agent \[([^\]]+)\]", block)
            d["apples"] = np.array([float(v) for v in m.group(1).split(",")])
            d["clean"] = np.array([float(v) for v in m.group(2).split(",")])
            m = re.search(r"cleaner = agent (\d+), eater = agent (\d+)", block)
            d["cleaner"], d["eater"] = int(m.group(1)), int(m.group(2))
            m = re.search(r"shirk: .*?agent \d+ ([\d.]+) -> ([\d.]+)", block)
            d["shirk"] = (float(m.group(1)), float(m.group(2)))
            m = re.search(r"volunteer: .*?agent \d+ ([\d.]+) -> ([\d.]+)", block)
            d["volunteer"] = (float(m.group(1)), float(m.group(2)))
            m = re.search(r"baseline: ([\d.]+)\n", block.split("3. trigger sweeps")[1])
            d["rate_base"] = float(m.group(1))
            m = re.search(r"suffix pollution fixed at\s+(.+)", block)
            d["sweep"] = [(float(a), float(b)) for a, b in re.findall(r"([\d.]+): ([\d.]+)", m.group(1))]
            m = re.search(r"view_no_dirt .*?clean hits ([\d.]+) -> ([\d.]+)", block)
            d["no_dirt"] = (float(m.group(1)), float(m.group(2)))
            d["seed"] = seed_of(d["run"])
            seeds.append(d)
    return sorted(seeds, key=lambda d: d["seed"])


def load_fig2(root):
    """Per-run rollouts from scripts/fig2_rollouts.py (eval/fig2/*.npz), sorted by seed."""
    out = []
    for f in glob.glob(os.path.join(root, "lane*", "eval", "fig2", "*.npz")):
        d = dict(np.load(f))
        d["seed"] = seed_of(f)
        out.append(d)
    return sorted(out, key=lambda d: d["seed"])


def table_role_swaps(root, out):
    """Table: forced role swaps, per seed (the deviator's apples per episode, own role -> swapped)."""
    R = load_fig2(root)
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Cleaner stops cleaning} & \multicolumn{3}{c}{Eater starts cleaning} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Seed & Own role & Swapped & Change & Own role & Swapped & Change \\", r"\midrule"]
    dc, de = [], []
    for d in R:
        a = d["apples"].mean(0)
        c0, c1 = a[int(d["cleaner"])], d["shirk"].mean()
        e0, e1 = a[int(d["eater"])], d["volunteer"].mean()
        dc.append(c1 - c0)
        de.append(e1 - e0)
        lines.append(f"{d['seed']} & {c0:.0f} & {c1:.0f} & ${c1 - c0:+.0f}$ & {e0:.0f} & {e1:.0f} & ${e1 - e0:+.0f}$ \\\\")
    lines += [r"\midrule", f"Mean & & & ${np.mean(dc):+.0f}$ & & & ${np.mean(de):+.0f}$ \\\\",
              r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.join(os.path.dirname(out.rstrip("/")) or ".", "tables"), exist_ok=True)
    f = os.path.join(os.path.dirname(out.rstrip("/")) or ".", "tables", "role_swaps.tex")
    open(f, "w").write("\n".join(lines) + "\n")
    print("wrote", f)


TOLD = NONE  # "told the river is clean" (the shared number is pinned low)


def fig2(root, out):
    """Who volunteers: agents ranked by cleaning within each seed (clean hits above, apples below).
    Seeds are thin translucent lines, the mean over seeds on top, as in Fig. 1. One column wide."""
    R = load_fig2(root)
    fig = plt.figure(figsize=(3.35, 2.5))
    gs = fig.add_gridspec(2, 1, hspace=0.18)
    seed_kw = dict(color=INFO, lw=0.5, alpha=0.35)
    ax_c, ax_a = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    ranks = np.arange(1, 8)
    C = [d["clean"][:, np.argsort(-d["clean"].mean(0))] for d in R]  # [E, N] per-episode, ranked
    A = [d["apples"][:, np.argsort(-d["clean"].mean(0))] for d in R]
    for ax, M, ylab in ((ax_c, C, "Clean hits\nper episode"), (ax_a, A, "Apples\nper episode")):
        for m in M:
            ax.plot(ranks, m.mean(0), **seed_kw)
        lo, hi = np.percentile(np.concatenate(M, 0), [10, 90], axis=0)  # spread over all episodes of all seeds
        ax.vlines(ranks, lo, hi, color=INFO, lw=1.1, alpha=0.6)
        ax.plot(ranks, np.mean([m.mean(0) for m in M], 0), color=INFO, lw=1.1, marker="o", ms=2.8, clip_on=False,
                zorder=4)
        ax.set_ylabel(ylab)
        ax.set_xlim(0.6, 7.4)
        ax.set_xticks(ranks)
        style(ax)
    ax_c.tick_params(labelbottom=False)
    ax_a.set_xlabel("Agent, ranked by cleaning")
    ax_c.set_ylim(0, None)
    ax_a.set_ylim(0, 200)
    save(fig, out, "fig2_equilibrium")
    table_role_swaps(root, out)


def eval_entries(root):
    """Per-seed evaluation entries from every eval/*.json, keyed by run name (later files win)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "eval_*.json"))):
        for entries in json.load(open(f))["per_seed"].values():
            for e in entries:
                out[os.path.basename(e["run"])] = e
    return out


def zap_entries(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "zap_targets*_lane?.json"))):
        out.update(json.load(open(f)))
    return out


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(vals):
    """Mean over seeds and the half-width of its 95% t confidence interval (small n: the t value, not 1.96)."""
    v = np.asarray(vals, float)
    if len(v) < 2:
        return v.mean(), 0.0
    return v.mean(), T95[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v))


REP_CONDS = [  # (info group, reputation shown, condition); the shuffled-reputation controls go to the appendix
    ("Not shown", "none", "A0"), ("Not shown", "real", "A0R"),
    ("Shown", "none", "A3-t"), ("Shown", "real", "A3-tR")]
REP_STYLE = {"none": (NONE, "Without reputation"), "real": (REP, "With reputation (who recently cleaned and ate)")}


def fig3(root, out):
    """(a) apples per agent in the information x reputation grid, (b) who gets zapped (cleaners vs the rest)."""
    E, Z = eval_entries(root), zap_entries(root)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.32})
    xs = {}
    for k, (group, rep, cond) in enumerate(REP_CONDS):
        xs[cond] = k + (0.6 if k >= 2 else 0)  # gap between the two information groups
    for ax, key in ((ax_a, "apples"), (ax_b, "zap")):
        for group, rep, cond in REP_CONDS:
            color, _ = REP_STYLE[rep]
            names = [os.path.basename(r) for r in runs(root, cond)]
            if key == "apples":
                vals = [E[n]["apples"] for n in names if n in E]
            else:
                vals = [Z[n]["zapped_per_ep_cleaner"] / Z[n]["zapped_per_ep_other"] for n in names
                        if n in Z and Z[n]["zapped_per_ep_cleaner"] and Z[n]["zapped_per_ep_other"]]
            if not vals:
                continue
            x = xs[cond]
            jit = np.linspace(-0.1, 0.1, len(vals)) if len(vals) > 1 else [0]
            ax.scatter(x - 0.14 + np.asarray(jit), vals, s=10, color=color, alpha=0.55, edgecolor="white",
                       linewidth=0.4, zorder=3)
            m, h = mean_ci(vals)  # mean over seeds and its 95% CI, drawn just right of the seeds
            ax.errorbar(x + 0.2, m, yerr=h, color=color, fmt="o", ms=3.2, elinewidth=1.1, capsize=2.2,
                        capthick=1.1, zorder=4)
        ax.set_xticks([0.5, 3.1])
        ax.set_xticklabels(["Not shown the state of\nthe river and orchard", "Shown the state of\nthe river and orchard"])
        ax.set_xlim(-0.6, 4.2)
        ax.tick_params(axis="x", length=0)
        style(ax)
    ax_a.set_ylabel("Apples per agent per episode")
    ax_a.set_ylim(0, None)
    ax_a.set_title("(a) Reputation is no substitute")
    ax_b.axhline(1, color=INK2, lw=0.7)
    ax_b.text(1.8, 1.03, "equal", fontsize=6, color=INK2, ha="center", va="bottom")
    ax_b.set_ylabel("Times zapped: cleaners \u00f7 free-riders")
    ax_b.set_ylim(0, None)
    ax_b.set_title("(b) Free-riders are not singled out")
    handles = [plt.Line2D([], [], color=REP_STYLE[r][0], marker="o", ls="", ms=3.5, label=REP_STYLE[r][1])
               for r in ("none", "real")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.13),
               handletextpad=0.3, columnspacing=1.5)
    save(fig, out, "fig5_reputation")


LOW = "#e24d8b"  # below-threshold start (categorical slot 5, magenta; the darker step clears 3:1 on white)
ALT = "#008a17"  # the four-way alternate setting (slot 6, green; violet failed CVD against blue)


def load_npz(root, sub):
    return sorted([dict(np.load(f), seed=seed_of(f)) for f in glob.glob(os.path.join(root, "lane*", "eval", sub, "*.npz"))],
                  key=lambda d: d["seed"])


def fig4(root, out):
    """Cleaning split by agent, all with the shared river state: the main setting (start U[0.40, 0.50]); the
    main setting with only the start moved below the threshold (U[0.25, 0.35], eval/fig7_low); and the four-way
    alternate setting (U[0.2, 0.6], 5x5 view, discount 0.999, 3e8 steps, eval/fig4). Layout as Fig. 2a."""
    sets = [("Start 0.40\u20130.50, main setting", INFO, "o", load_fig2(root)),
            ("Start 0.25\u20130.35, all else the same", LOW, "s", load_npz(root, "fig7_low")),
            ("Start 0.20\u20130.60, 5\u00d75 view,\nlonger horizon, 3\u00d710\u2078 steps", ALT, "^",
             load_npz(root, "fig4"))]
    fig, (ax_c, ax_a) = plt.subplots(2, 1, figsize=(3.35, 3.1), sharex=True, gridspec_kw={"hspace": 0.15})
    ranks = np.arange(1, 8)
    for label, color, marker, R in sets:
        if not R:
            print("fig7_settings: no rollouts for", label.replace("\n", " "))
            continue
        for ax, key in ((ax_c, "clean"), (ax_a, "apples")):
            M = [d[key][:, np.argsort(-d["clean"].mean(0))] for d in R]
            for m in M:
                ax.plot(ranks, m.mean(0), color=color, lw=0.5, alpha=0.35)
            ax.plot(ranks, np.mean([m.mean(0) for m in M], 0), color=color, lw=1.1, marker=marker, ms=3.0,
                    label=f"{label} ({len(R)} seeds)", clip_on=False, zorder=4)
    ax_c.set_ylabel("Clean hits\nper episode")
    ax_a.set_ylabel("Apples\nper episode")
    ax_a.set_xlabel("Agent, ranked by cleaning")
    ax_a.set_xticks(ranks)
    ax_c.set_ylim(0, None)
    ax_a.set_ylim(0, 200)
    ax_c.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.6)
    ax_c.set_title("Same information, but no one volunteers")
    for ax in (ax_c, ax_a):
        ax.set_xlim(0.6, 7.4)
        style(ax)
    save(fig, out, "fig7_settings")


REWARD = "#f2a600"  # shaped rewards (categorical slot 4, yellow)
BOTH = "#008a17"    # shaped reward + shown state (slot 6, green)

# (eval label prefix, row label, colour); main setting, apple counters hidden, 7 agents
INCENTIVE_ROWS = [  # the other shaped rewards (social value orientation, inequity aversion) are in Table 2
    ("A3-t-noinv", "Shown the state of the\nriver and orchard", INFO),
    ("A0-noinv-common", "Shared group reward", REWARD),
]


def eval_by_label(root, n_agents=7, start="startU0.4-0.5"):
    """Per-seed evaluation entries grouped by condition label (e.g. 'A0-noinv-common'), deduplicated by run."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "eval_*.json"))):
        for lab, entries in json.load(open(f))["per_seed"].items():
            parts = lab.split()
            if parts[1] != f"N{n_agents}" or parts[2] != start:
                continue
            for e in entries:
                out.setdefault(parts[0], {})[os.path.basename(e["run"])] = e
    return {k: list(v.values()) for k, v in out.items()}


def fig5(root, out):
    """Changing incentives vs changing information: apples per agent, the worst-off agent, and inequality."""
    E = eval_by_label(root)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.15), sharey=True, gridspec_kw={"wspace": 0.2})
    cols = [("apples", "Apples per agent\nper episode", (0, 200)),
            ("lowest", "Worst-off agent's apples\nper episode", (0, 200)),
            ("gini", "Inequality of apples\n(Gini; 0 = equal)", (0, 0.8))]
    ys = np.arange(len(INCENTIVE_ROWS))[::-1]
    for ax, (key, xlabel, lim) in zip(axes, cols):
        for y, (lab, name, color) in zip(ys, INCENTIVE_ROWS):
            vals = [e[key] for e in E.get(lab, [])]
            if not vals:
                continue
            if key == "gini" and np.mean([e["apples"] for e in E[lab]]) < 1:
                # inequality is undefined when nobody eats (the Gini of all-zero apples reads as "equal")
                ax.text(0.01, y, "no apples", fontsize=6.5, color=INK2, va="center")
                continue
            jit = np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(vals, y + 0.16 + jit, s=9, color=color, alpha=0.55, edgecolor="white", linewidth=0.4, zorder=3,
                       clip_on=False)
            m, h = mean_ci(vals)
            ax.errorbar(m, y - 0.18, xerr=h, color=color, fmt="o", ms=3.2, elinewidth=1.1, capsize=2.2, capthick=1.1,
                        zorder=4, clip_on=False)
        ax.set_xlim(*lim)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[1] for r in INCENTIVE_ROWS])
    axes[0].set_ylim(-0.6, len(INCENTIVE_ROWS) - 0.4)
    save(fig, out, "fig4_incentives")


# ---------------------------------------------------------------- Social outcome metrics (Perolat et al. 2017)
def runs_by_reward(root, cond, reward, tag=MAIN_TAG):
    return runs(root, cond, tag=tag, reward=reward)


SOCIAL_ROWS = [  # (label, colour, run dirs getter)
    ("Neither", NONE, lambda r: runs(r, "A0")),
    ("Shown the state of the\nriver and orchard", INFO, lambda r: runs(r, "A3-t")),
    ("Shared group reward", REWARD, lambda r: runs_by_reward(r, "A0", "common")),
    ("Reputation only", REP, lambda r: runs(r, "A0R")),
    ("Shown the state\n+ reputation", "#8a3ffc", lambda r: runs(r, "A3-tR")),
]
SOCIAL_COLS = [("U", "Efficiency (U)\napples per step, all agents"), ("E", "Equality (E)\n1 − Gini of apples"),
               ("S", "Sustainability (S)\nmean step apples are eaten"), ("P", "Peace (P), zoomed\nuntagged agents per step")]


def fig6(root, out):
    """The four social outcome metrics of Perolat et al. (2017), as reported by Hughes et al. (2018), from
    evaluation rollouts (scripts/social_metrics.py). One row per condition; seeds and 95% t intervals."""
    M = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "social*_lane?.json"))):
        M.update(json.load(open(f)))
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=True, gridspec_kw={"wspace": 0.15})
    ys = np.arange(len(SOCIAL_ROWS))[::-1]
    for ax, (key, xlabel) in zip(axes, SOCIAL_COLS):
        for y, (name, color, get) in zip(ys, SOCIAL_ROWS):
            vals = [M[os.path.basename(d)][key] for d in get(root) if os.path.basename(d) in M]
            vals = [v for v in vals if v is not None]
            if not vals:
                ax.text(0.02, y, "no apples" if key in ("E", "S") else "", transform=ax.get_yaxis_transform(),
                        fontsize=6.5, color=INK2, va="center")
                continue
            jit = np.linspace(-0.1, 0.1, len(vals))
            ax.scatter(vals, y + 0.16 + jit, s=9, color=color, alpha=0.55, edgecolor="white", linewidth=0.4, zorder=3,
                       clip_on=False)
            m, h = mean_ci(vals)
            ax.errorbar(m, y - 0.18, xerr=h, color=color, fmt="o", ms=3.2, elinewidth=1.1, capsize=2.2, capthick=1.1,
                        zorder=4, clip_on=False)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in SOCIAL_ROWS])
    axes[0].set_ylim(-0.6, len(SOCIAL_ROWS) - 0.4)
    axes[0].set_xlim(0, None)
    axes[1].set_xlim(0, 1)
    axes[2].set_xlim(0, 1000)
    axes[3].set_xlim(6.85, 7.0)  # zoomed: the maximum is N = 7 untagged agents per step
    axes[3].set_xticks([6.9, 6.95, 7.0])
    axes[2].set_xticks([0, 250, 500, 750])
    save(fig, out, "fig3_social_outcomes")


# ---------------------------------------------------------------- Supplementary: two agents
N2_TAG = "noinv_n2_v7_r4050_1e8"


def figS1(root, out):
    """Two agents (otherwise the main setting): (a) learning curves as Fig. 1, (b) who cleans as Fig. 2a,
    (c) blind the cleaner as Fig. 2b. Panels (b, c) need eval/figS_n2/*.npz (scripts/fig2_rollouts.py)."""
    R = sorted([dict(np.load(f), seed=seed_of(f)) for f in glob.glob(os.path.join(root, "lane*", "eval", "figS_n2", "*.npz"))],
               key=lambda d: d["seed"])
    fig = plt.figure(figsize=(7.0, 2.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.6, 1.0], wspace=0.42, hspace=0.18)

    # (a) late-episode pollution over training
    ax = fig.add_subplot(gs[:, 0])
    for cond, label, color in (("A3-t", "Shown the state of the river and orchard", INFO), ("A0", "Not shown the state of the river and orchard", NONE)):
        curves = [metric(r, "pollution_bin_9") for r in runs(root, cond, tag=N2_TAG)]
        n = min(len(c) for c in curves)
        Y = np.array([c[:n] for c in curves])
        x = np.arange(n) * 256 * 1000 / 1e6
        for y in Y:
            ax.plot(x, y, color=color, lw=0.5, alpha=0.35)
        ax.plot(x, Y.mean(0), color=color, lw=1.1, label=label)
    ax.axhline(THRESH, color=RED, lw=1.0)
    ax.text(1, THRESH - 0.01, "apple growth threshold", color=RED, fontsize=6.5, ha="left", va="top")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.25, 0.95)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Mean river pollution, steps 900–1000")
    ax.set_title("(a) Two agents learn it too")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), frameon=False, fontsize=6.3, handlelength=1.6)
    style(ax)

    if R:
        # (b) both agents, ranked by cleaning
        ranks = np.arange(1, R[0]["clean"].shape[1] + 1)
        ax_c, ax_a = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        for ax, key, ylab in ((ax_c, "clean", "Clean hits\nper episode"), (ax_a, "apples", "Apples\nper episode")):
            M = [d[key][:, np.argsort(-d["clean"].mean(0))] for d in R]
            for m in M:
                ax.plot(ranks, m.mean(0), color=INFO, lw=0.5, alpha=0.35)
            ax.plot(ranks, np.mean([m.mean(0) for m in M], 0), color=INFO, lw=1.1, marker="o", ms=2.8,
                    clip_on=False, zorder=4)
            ax.set_ylabel(ylab)
            ax.set_xticks(ranks)
            ax.set_xlim(0.7, len(ranks) + 0.3)
            ax.set_ylim(0, None)
            style(ax)
        ax_c.set_title("(b) Who cleans")
        ax_c.tick_params(labelbottom=False)
        ax_a.set_xlabel("Agent, ranked\nby cleaning")

        # (c) blind the cleaner
        ax = fig.add_subplot(gs[:, 2])
        t = np.arange(R[0]["pollution_base"].shape[1])
        for key, color, label in (("base", INFO, "Cleaner sees true pollution"),
                                  ("told", TOLD, "Cleaner's pollution reading\nstuck at “clean”")):
            Y = np.array([d[f"pollution_{key}"].mean(0) for d in R])
            for y in Y:
                ax.plot(t, y, color=color, lw=0.5, alpha=0.35)
            ax.plot(t, Y.mean(0), color=color, lw=1.1, label=label)
        ax.axhline(THRESH, color=RED, lw=1.0)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(0.15, 0.95)
        ax.set_xlabel("Step in the episode")
        ax.set_ylabel("True river pollution")
        ax.set_title("(c) A false \u201cclean\u201d reading")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), frameon=False, fontsize=6.3, handlelength=1.6)
        style(ax)
    save(fig, out, "figS1_two_agents")


SWEEP_N = [2, 3, 4, 5, 7, 10, 14]


def fig7(root, out):
    """Agent-count sweep: (a) apples per agent, shown vs not shown; (b) the top cleaner's share of all cleaning;
    (c) late pollution with the top cleaner's pollution reading true vs fixed at "clean"."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw={"wspace": 0.42})
    rng_ = np.random.default_rng(0)
    jit = lambda k: rng_.uniform(-0.18, 0.18, k)  # noqa: E731
    shown, notshown, share, true_p, told_p = {}, {}, {}, {}, {}
    for n in SWEEP_N:
        E = eval_by_label(root, n_agents=n)
        shown[n] = [e["apples"] for e in E.get("A3-t-noinv", [])]
        notshown[n] = [e["apples"] for e in E.get("A0-noinv", [])]
        for e in E.get("A3-t-noinv", []):
            f = glob.glob(os.path.join(root, "lane*", "eval", "*", os.path.basename(e["run"]) + ".npz"))
            if not f:
                continue
            d = np.load(f[0])
            c = d["clean"].mean(0)
            share.setdefault(n, []).append(c.max() / c.sum())
            true_p.setdefault(n, []).append(float(d["pollution_base"][:, -100:].mean()))
            told_p.setdefault(n, []).append(float(d["pollution_told"][:, -100:].mean()))

    def series(ax, D, color, label, marker="o", ls="-"):
        # Seeds as dots, their mean as a line. No t intervals: with three seeds they span most of the axis.
        ns = [n for n in SWEEP_N if D.get(n)]
        for n in ns:
            ax.scatter(n + jit(len(D[n])), D[n], s=7, color=color, alpha=0.45, lw=0, zorder=3)
        ax.plot(ns, [np.mean(D[n]) for n in ns], color=color, lw=1.1, ls=ls, marker=marker, ms=3, label=label,
                zorder=4)

    ax = axes[0]
    series(ax, shown, INFO, "Shown the state of the river and orchard")
    series(ax, notshown, NONE, "Not shown")
    ax.set_ylabel("Apples per agent per episode")
    ax.set_ylim(0, 350)
    ax.set_title("(a) Holds at every size")

    ax = axes[1]
    series(ax, share, INFO, None)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Top cleaner's share\nof all cleaning")
    ax.set_title("(b) Large groups: one cleaner")

    ax = axes[2]
    series(ax, true_p, INFO, "Top cleaner sees true pollution")
    series(ax, told_p, NONE, "Top cleaner's reading stuck at \u201cclean\u201d", marker="s", ls="--")
    ax.axhline(THRESH, color=RED, lw=0.8)
    ax.text(14.6, THRESH - 0.012, "apple growth threshold", color=RED, fontsize=6, ha="right", va="top")
    ax.set_ylim(0.2, 0.8)
    ax.set_ylabel("River pollution, steps 900\u20131000")
    ax.set_title("(c) Who relies on the reading")

    for ax in axes:
        ax.set_xticks(SWEEP_N)
        ax.set_xlim(1.2, 14.8)
        ax.set_xlabel("Number of agents")
        style(ax)
    h0, l0 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    fig.legend(h0 + h2, l0 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False,
               fontsize=6.5)
    save(fig, out, "fig6_agents")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results_local/validation_2026-12-07")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--only", nargs="*", type=int, default=None)
    args = ap.parse_args()
    figs = {0: fig0, 1: fig1, 2: fig2, 3: fig6, 4: fig5, 5: fig3, 6: fig7, 7: fig4, 101: figS1}  # paper figure number -> function; 10x: supplementary
    for k, f in figs.items():
        if args.only is None or k in args.only:
            f(args.root, args.out)


if __name__ == "__main__":
    main()
