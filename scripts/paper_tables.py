"""Appendix tables for the paper, from local evaluation outputs (no GPU).

  python scripts/paper_tables.py [--root results_local/validation_2026-12-07] [--out paper/tables]

Writes, and prints as markdown:
  summary.tex        every condition: seeds holding the river, apples per agent (mean, 95% t CI over seeds),
                     worst-off agent, late pollution, cleaning, agents averaging >= 10 cleaning hits per episode
                     (one number per seed), times zapped (cleaners / the rest)
  held_inputs.tex    the shared numbers held at their mean, one at a time and all together
  false_reading.tex  the top cleaner's pollution reading fixed at "clean": its cleaning and the river
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from paper_figures import eval_by_label, mean_ci, zap_entries  # noqa: E402

MAIN = ("startU0.4-0.5", 7)
ALT = ("startU0.2-0.6", 7)
TWO = ("startU0.4-0.5", 2)

# (section, label, eval label, setting)
SUMMARY_ROWS = [
    ("Main setting, seven agents, individual reward", None, None, None),
    (None, "Not shown the state", "A0-noinv", MAIN),
    (None, "Shown the state of the river and orchard", "A3-t-noinv", MAIN),
    (None, "Reputation only", "A0R-noinv", MAIN),
    (None, "Reputation only, shuffled among agents", "A0Rs-noinv", MAIN),
    (None, "Shown the state + reputation", "A3-tR-noinv", MAIN),
    (None, "Shown the state + shuffled reputation", "A3-tRs-noinv", MAIN),
    ("Main setting, seven agents, shared group reward (not shown the state)", None, None, None),
    (None, "Shared group reward", "A0-noinv-common", MAIN),
    ("Orchard healthy at the start (start pollution 0.25-0.35; otherwise the main setting)", None, None, None),
    (None, "Not shown the state", "A0-noinv", ("startU0.25-0.35", 7)),
    (None, "Shown the state", "A3-t-noinv", ("startU0.25-0.35", 7)),
    ("Two agents (otherwise the main setting)", None, None, None),
    (None, "Not shown the state", "A0-noinv", TWO),
    (None, "Shown the state", "A3-t-noinv", TWO),
    ("Group size (otherwise the main setting; seven agents above)", None, None, None),
    (None, "3 agents, shown the state", "A3-t-noinv", ("startU0.4-0.5", 3)),
    (None, "4 agents, shown the state", "A3-t-noinv", ("startU0.4-0.5", 4)),
    (None, "5 agents, shown the state", "A3-t-noinv", ("startU0.4-0.5", 5)),
    (None, "10 agents, shown the state", "A3-t-noinv", ("startU0.4-0.5", 10)),
    (None, "14 agents, shown the state", "A3-t-noinv", ("startU0.4-0.5", 14)),
    (None, "14 agents, not shown the state", "A0-noinv", ("startU0.4-0.5", 14)),
    ("Alternate setting (start pollution 0.20-0.60, 5x5 view, gamma 0.999, 3e8 steps)", None, None, None),
    (None, "Not shown the state", "A0-noinv", ALT),
    (None, "Shown the state", "A3-t-noinv", ALT),
]

HELD_ROWS = [("none", "Nothing held (as trained)"), ("pollution", "River pollution"), ("apples", "Apple level"),
             ("agents_at_river", "Share of agents at the river"), ("all", "All three")]

FALSE_SETS = [("2 agents", "figS_n2", ""), ("3 agents", "figS_agents", "_n3_"), ("4 agents", "figS_agents", "_n4_"),
              ("5 agents", "figS_agents", "_n5_"), ("7 agents (main setting)", "fig2", ""),
              ("10 agents", "figS_agents", "_n10_"), ("14 agents", "figS_agents", "_n14_"),
              ("Alternate setting, 7 agents", "fig4", "")]


def fmt_ci(vals, d=0):
    """Mean [95% t CI] over seeds. Counts cannot go below 0, so the lower bound is shown as at least 0."""
    m, h = mean_ci(vals)
    lo, hi = max(m - h, 0.0), max(m + h, 0.0)
    m = max(m, 0.0)
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if len(vals) > 1 else f"{m:.{d}f}"


def rng(vals, d=2):
    return f"{min(vals):.{d}f}-{max(vals):.{d}f}" if len(vals) > 1 else f"{vals[0]:.{d}f}"


def summary(root):
    cache, Z = {}, zap_entries(root)
    head = ["Condition", "Seeds", "River held", "Apples per agent", "Worst-off agent", "Late pollution",
            "Cleaning hits, all agents", "Agents that clean, per seed", "Zapped: cleaners / rest"]
    rows = []
    for section, label, lab, setting in SUMMARY_ROWS:
        if section:
            rows.append(("section", section))
            continue
        start, n = setting
        E = cache.setdefault(setting, eval_by_label(root, n_agents=n, start=start))
        es = E.get(lab, [])
        if not es:
            rows.append(("row", [label, "0", "", "", "", "", "", "", ""]))
            continue
        held = sum(e["river_held"] or 0 for e in es)
        z = [Z[os.path.basename(e["run"])] for e in es if os.path.basename(e["run"]) in Z]
        z = [x["zapped_per_ep_cleaner"] / x["zapped_per_ep_other"] for x in z
             if x.get("zapped_per_ep_cleaner") and x.get("zapped_per_ep_other")]
        rows.append(("row", [label, str(len(es)), f"{held} of {len(es)}", fmt_ci([e["apples"] for e in es]),
                             fmt_ci([e["lowest"] for e in es]), rng([e["bin9_pollution"] for e in es]),
                             f"{np.mean([e['clean_hits'] * n for e in es]):.0f}",
                             ", ".join(str(e["cleaners"]) for e in sorted(es, key=lambda e: e["seed"])),
                             f"{np.mean(z):.2f} ({len(z)})" if z else "--"]))
    return head, rows


def held_inputs(root):
    D = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "suffix_ablation_lane?.json"))):
        D.update(json.load(open(f)))
    head = ["Held at its mean", "Seeds", "Share of late steps below threshold", "Late pollution",
            "Apples per agent", "Top cleaner's hits"]
    rows = []
    for key, label in HELD_ROWS:
        v = [r[key] for r in D.values()]
        rows.append(("row", [label, str(len(v)), rng([x["held"] for x in v]), rng([x["late_pollution"] for x in v]),
                             fmt_ci([x["apples_per_agent"] for x in v]),
                             fmt_ci([x["top_cleaner_hits"] for x in v])]))
    return head, rows


def false_reading(root):
    head = ["Setting", "Seeds", "Cleaner's hits, true reading", "Cleaner's hits, reading fixed at clean",
            "Late pollution, true", "Late pollution, fixed at clean", "Seeds above threshold, fixed"]
    rows = []
    for label, sub, key in FALSE_SETS:
        fs = [f for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", sub, "*.npz"))) if key in f]
        if not fs:
            continue
        hb, ht, pb, pt = [], [], [], []
        for f in fs:
            d = np.load(f)
            hb.append(d["cleaner_clean_base"].sum(1).mean())
            ht.append(d["cleaner_clean_told"].sum(1).mean())
            pb.append(d["pollution_base"][:, -100:].mean())
            pt.append(d["pollution_told"][:, -100:].mean())
        rows.append(("row", [label, str(len(fs)), f"{np.mean(hb):.0f} ({rng(hb, 0)})", f"{np.mean(ht):.0f} ({rng(ht, 0)})",
                             rng(pb), rng(pt), f"{sum(p > 0.4 for p in pt)} of {len(fs)}"]))
    return head, rows


def transfer(root, path="results_local/transfer/transfer.json"):
    """Policies evaluated at fixed start pollution levels (scripts/transfer_eval.py), grouped by the start range
    they were trained on. A seed holds the river when its late pollution (last 100 steps) is below 0.4."""
    D = {}
    for f in sorted(glob.glob(os.path.join(root, "lane*", "eval", "transfer*_lane?.json"))):  # experiments/paper_analysis.sh
        D.update(json.load(open(f)))
    if os.path.exists(path):  # the single file used for the submitted draft
        D.update(json.load(open(path)))
    if not D:
        return None, None
    groups = [("r4050", "dead"), ("r2535", "healthy")]
    head = ["Start pollution", "Trained dead: river held", "Trained dead: apples per agent",
            "Trained healthy: river held", "Trained healthy: apples per agent"]
    rows = []
    for lv in sorted(next(iter(D.values())).keys()):
        cells = [lv + (" (healthy)" if float(lv) < 0.4 else "")]
        for tag, _ in groups:
            v = [r[lv] for k, r in D.items() if tag in k and lv in r]
            cells += [f"{sum(x['late'] < 0.4 for x in v)} of {len(v)}", fmt_ci([x["apples"] for x in v])]
        rows.append(("row", cells))
    return head, rows


def tex_escape(s):
    return (s.replace("%", r"\%").replace("0.20-0.60", "0.20--0.60").replace("0.25-0.35", "0.25--0.35").replace("5x5", r"5$\times$5")
             .replace("gamma 0.999", r"$\gamma = 0.999$").replace("3e8", r"$3\times10^8$"))


def write_tex(path, head, rows):
    lines = [r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for kind, r in rows:
        if kind == "section":
            lines.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (len(head), tex_escape(r)))
        else:
            lines.append(" & ".join(tex_escape(c).replace("-", "--") if c[:1].isdigit() else tex_escape(c)
                                    for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def print_md(title, head, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for kind, r in rows:
        print(f"| **{r}** |" + " |" * (len(head) - 1) if kind == "section" else "| " + " | ".join(r) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results_local/validation_2026-12-07")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, title, fn in (("summary", "Summary of every condition", summary),
                            ("held_inputs", "Shared numbers held at their mean (shown the state)", held_inputs),
                            ("false_reading", "Cleaner's pollution reading fixed at clean", false_reading),
                            ("transfer", "Trained policies evaluated at other start pollution levels",
                             lambda root: transfer(root))):
        head, rows = fn(args.root)
        if head is None:
            continue
        write_tex(os.path.join(args.out, f"{name}.tex"), head, rows)
        if name == "transfer":  # grouped two-level header instead of the generic one
            body = [" & ".join(c.replace("-", "--") for c in r) + r" \\" for _, r in rows]
            open(os.path.join(args.out, "transfer.tex"), "w").write("\n".join(
                [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r" & \multicolumn{2}{c}{Trained: orchard dead at start} & \multicolumn{2}{c}{Trained: orchard healthy at start} \\",
                 r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                 r"Start pollution (evaluation) & River held & Apples per agent & River held & Apples per agent \\",
                 r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}"]) + "\n")
        print_md(title, head, rows)


if __name__ == "__main__":
    main()
