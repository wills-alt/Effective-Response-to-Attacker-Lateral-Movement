"""analysis.py -- figures and tables of Section 5 from results.csv.

Statistics (separate from the plotting, so the figures can be redesigned freely):
  load            results.csv -> DataFrame
  select          runs of one scenario (configurations of experiments.scenarios())
  compare         ODS vs another defender on one metric: means, 95% CIs, Wilcoxon p, mark
Figures and table (one row of panels per graph type):
  fig_price       Fig. A (S1): ODS vs ODS-full against q (m0 = 0) and m0 (q = 0)
  fig_vs          Fig. B (S2/S3) and Fig. C (S4/S5): metrics against T, one row per attacker
  fig_scalability Fig. D (S6): time per decision and metrics against |V|, ODS vs ODS-LP, ODS-C, NOU
  fig_lanl        Fig. E: LANL, two targets, complete information, ODS vs GCS/DDS/MTDS and NOU, against T
  latex_table     all metrics, mean +- 95% CI, with the Wilcoxon marks

Pairs: the same (graph, n, graph_seed, seed) and configuration except the defender, so the
runs are the same intrusions. One Wilcoxon test per comparison over all pairs (10 graphs x 100
runs). Marks: ^ ODS significantly better (p < 0.05), v significantly worse, none otherwise.

Usage: python analysis.py results.csv --outdir figures
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import experiments as X

ALPHA = 0.05
# direction in which a metric is better for the defender (+1: higher, -1: lower)
BETTER = {"target_reached": -1, "contained": +1, "min_dist": +1, "infected": -1, "delay": +1,
          "isolated": -1, "unnecessary": -1, "connectivity": +1, "decision_time": -1, "payoff": +1,
          "first_capture": +1}
LABEL = {"target_reached": "target reached (%)", "contained": "contained (%)",
         "min_dist": "min. distance", "infected": "infected nodes", "delay": "delay (%)",
         "isolated": "isolated nodes", "unnecessary": "unnecessary isolations",
         "connectivity": "connectivity", "decision_time": "time per decision (ms)",
         "payoff": "stage payoff", "first_capture": "first-capture distance"}
SCALE = {"target_reached": 100, "contained": 100, "decision_time": 1000}   # % and ms
# metrics of the figures, and of the tables (contained, isolated nodes and time: tables only)
KEY = ["target_reached", "delay", "min_dist", "first_capture"]
TABLE = ["target_reached", "contained", "min_dist", "delay", "first_capture", "isolated", "decision_time"]
STYLE = {"ODS": ("#257de0", "-"), "ODS-full": ("#257de0", "--"), "ODS-LP": ("#008a17", "--"),
         "NOU": ("#6a4ce2", ":"), "ODS-C": ("#ec4647", "-."), "GCS": ("#f47230", "--"), "DDS": ("#00b894", ":"),
         "MTDS": ("#f2a600", "-."), "GCS-R": ("#f47230", "--"), "DDS-R": ("#00b894", ":"),
         "MTDS-R": ("#f2a600", "-."), "RDS": ("#ee7fac", ":")}
PAIR = ["graph", "n", "graph_seed", "seed"]
CONF = ["attacker", "q", "m0", "T"]


# ----------------------------------------------------------------------------- statistics
def load(paths) -> pd.DataFrame:
    """One or several result files (e.g. results.csv and results_layered.csv)."""
    paths = [paths] if isinstance(paths, str) else paths
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    over = df["outcome"] == "belief_overflow"
    if over.any():                                    # runs stopped by the belief safety limit
        print(f"excluded {over.sum()} run(s) whose belief exceeded the safety limit:")
        print(df[over].groupby(["graph", "n", "defender", "q", "m0"]).size().to_string())
        df = df[~over].copy()
    df["full"] = df["full"].astype(str) == "True"
    df["label"] = np.where(df["full"] & (df["defender"] == "ODS") & ~df["graph"].str.startswith("LANL"),
                           "ODS-full", df["defender"])           # LANL: complete information only
    return df


def select(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Runs belonging to a scenario (LANL rows match the default size N0)."""
    confs = (set(X.configurations([scenario])) | set(X.configurations([scenario], lanl=True))
             | set(X.configurations([scenario], layered=True)))
    key = list(zip(np.where(df["graph"].str.startswith("LANL"), X.N0, df["n"]), df["defender"], df["attacker"],
                   df["full"], df["q"].astype(float), df["m0"].astype(int), df["T"].astype(float)))
    return df[[k in confs for k in key]]


def _ci95(x):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(np.mean(x)) if len(x) else np.nan), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def compare(df: pd.DataFrame, other: str, metric: str, base: str = "ODS") -> dict:
    """Paired comparison base vs other on one metric, within df (one graph type, one setting).
    Returns the means, CIs, number of pairs, Wilcoxon p-value and mark (^, v or '')."""
    a = df[df["label"] == base].set_index(PAIR + CONF)[metric]
    b = df[df["label"] == other].set_index(PAIR + CONF)[metric]
    if {base, other} == {"ODS", "ODS-full"}:              # ODS-full runs have q = 0
        a = a.reset_index("q", drop=True); b = b.reset_index("q", drop=True)
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    res = {"base": _ci95(a), "other": _ci95(b), "n_pairs": len(j), "p": np.nan, "mark": ""}
    diff = (j["a"] - j["b"]).to_numpy(dtype=float)
    if len(diff) and not np.all(diff == 0):
        res["p"] = float(stats.wilcoxon(diff).pvalue)
        if res["p"] < ALPHA:
            res["mark"] = "^" if BETTER[metric] * diff.mean() > 0 else "v"
    return res


# ----------------------------------------------------------------------------- figures
def _panel(ax, x, df, labels, metric, xkey, base="ODS", logy=False):
    """One panel: metric against xkey for each defender. The base (reference) is drawn with diamonds;
    another defender's circle is filled if it differs significantly from the base (paired
    Wilcoxon) at that x, hollow otherwise."""
    s = SCALE.get(metric, 1)
    # small horizontal offset per defender, so that identical values stay visible side by side
    span = (max(x) - min(x)) if len(x) > 1 else 1.0
    for li, lab in enumerate(labels):
        color, ls = STYLE[lab]
        ys, filled = [], []
        for xv in x:
            sub = df[df[xkey] == xv]
            ys.append(_ci95(sub[sub["label"] == lab][metric])[0] * s)
            filled.append(lab != base and compare(sub, lab, metric, base)["mark"] != "")
        dx = (li - (len(labels) - 1) / 2) * 0.012 * span
        xs = [xv + dx for xv in x]
        ax.plot(xs, ys, color=color, ls=ls, lw=1.6, label=lab)
        for xv, y, f in zip(xs, ys, filled):
            if lab == base:                    # reference: diamond, never tested against itself
                ax.plot([xv], [y], marker="D", ms=4.5, color=color, mfc=color)
            else:                              # filled circle: significant vs the reference
                ax.plot([xv], [y], marker="o", ms=4.5, color=color, mfc=color if f else "white")
    # defenders with no value at all (e.g. no capture, target never reached): say so in the panel
    missing = [lab for lab in labels if df[df["label"] == lab][metric].dropna().empty and (df["label"] == lab).any()]
    if missing:
        why = {"first_capture": "never capture", "delay": "target never reached"}.get(metric, "no value")
    xlabel = xkey if xkey != "n" else "|V|"
    if missing:                                   # below the axis label, outside the plotting area
        xlabel += f"\n({why}: " + ", ".join(missing) + ")"
    ax.set_xlabel(xlabel); ax.set_ylabel(LABEL[metric])
    if logy:
        _readable_log_axis(ax)
    ax.grid(alpha=0.3)


def _readable_log_axis(ax):
    """Log y-axis whose values can be read: ticks at 1, 2, 5 x 10^k, labelled as plain numbers
    (0.5, 1, 2, 5, 10, ..., 1000), and limits extended to the nearest such ticks around the data,
    so that the extreme values (e.g. above 10^2 or below 10^0) always have a labelled tick."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()] or [np.array([1.0])]).astype(float)
    ys = ys[np.isfinite(ys) & (ys > 0)]
    if not len(ys):
        ax.set_yscale("log"); return
    ladder = np.array([m * 10.0 ** k for k in range(-4, 7) for m in (1, 2, 5)])
    lo = ladder[ladder <= ys.min()].max() if (ladder <= ys.min()).any() else ys.min()
    hi = ladder[ladder >= ys.max()].min() if (ladder >= ys.max()).any() else ys.max()
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.15, hi * 1.15)
    ticks = ladder[(ladder >= lo) & (ladder <= hi)]
    if len(ticks) > 8:                             # wide range: keep 1, 2, 5 only where it fits
        ticks = ladder[(ladder >= lo) & (ladder <= hi) & np.isin(ladder / 10.0 ** np.floor(np.log10(ladder) + 1e-9), [1, 5])]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def fig_price(df, graphs, path):
    """Fig. A (S1, |V| = N0): ODS vs ODS-full, two rows per graph type:
      x = q  with m0 = 0  (q = 0: no uncertainty, ODS = ODS-full)
      x = m0 with q = 0   (m0 = 0: no uncertainty, ODS = ODS-full)."""
    d = select(df, "S1")
    rows = 2
    fig, axes = plt.subplots(rows * len(graphs), len(KEY), figsize=(3.2 * len(KEY), 2.6 * rows * len(graphs)), squeeze=False)
    for gi, g in enumerate(graphs):
        dg = d[(d["graph"] == g) & (d["n"] == X.N0)]
        ful = dg[dg["label"] == "ODS-full"]                   # ODS-full: q is irrelevant (stored as 0)
        qs = sorted(dg[(dg["label"] == "ODS") & (dg["m0"] == 0)]["q"].unique())
        dq = pd.concat([dg[(dg["label"] == "ODS") & (dg["m0"] == 0)]]
                       + [ful[ful["m0"] == 0].assign(q=q) for q in qs])
        ms = sorted(dg[(dg["label"] == "ODS") & (dg["q"] == 0.0)]["m0"].unique())
        dm = pd.concat([dg[(dg["label"] == "ODS") & (dg["q"] == 0.0)], ful[ful["m0"].isin(ms)]])
        for mi, m in enumerate(KEY):
            _panel(axes[rows * gi, mi], qs, dq, ["ODS", "ODS-full"], m, "q", base="ODS")
            axes[rows * gi, mi].set_title(f"{g}, m0 = 0", fontsize=9)
            _panel(axes[rows * gi + 1, mi], ms, dm, ["ODS", "ODS-full"], m, "m0", base="ODS")
            axes[rows * gi + 1, mi].set_title(f"{g}, q = 0", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_vs(df, graphs, scen_eq, scen_ad, defenders, path):
    """Fig. B (S2/S3) or C (S4/S5): metrics against T; row 1 equilibrium, row 2 adaptive attacker."""
    fig, axes = plt.subplots(2 * len(graphs), len(KEY), figsize=(3.2 * len(KEY), 2.6 * 2 * len(graphs)), squeeze=False)
    for gi, g in enumerate(graphs):
        for ri, scen in enumerate((scen_eq, scen_ad)):
            d = select(df, scen); d = d[d["graph"] == g]
            for mi, m in enumerate(KEY):
                _panel(axes[2 * gi + ri, mi], X.T_SWEEP, d, ["ODS"] + defenders, m, "T")
                info = f"q = {X.Q0}, m0 = {X.M0}"
                axes[2 * gi + ri, mi].set_title(f"{g} ({info}), {'equilibrium' if ri == 0 else 'adaptive'} attacker", fontsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_scalability(df, graphs, path):
    """Fig. D (S6, full knowledge): time per decision (log), target reached, delay, minimum
    distance and first-capture distance against |V|, for ODS (closed form), ODS-LP and NOU [18]. A marker is filled if the
    defender differs significantly from ODS (paired Wilcoxon)."""
    d = select(df, "S6")
    d = d.assign(label=d["label"].replace("ODS-full", "ODS"))     # S6 is entirely full knowledge
    metrics = ["decision_time"] + KEY
    fig, axes = plt.subplots(len(graphs), len(metrics), figsize=(3.2 * len(metrics), 2.8 * len(graphs)), squeeze=False)
    for gi, g in enumerate(graphs):
        dg = d[d["graph"] == g]
        xs = sorted(dg["n"].unique())
        for mi, m in enumerate(metrics):
            _panel(axes[gi, mi], xs, dg, ["ODS", "ODS-LP", "ODS-C", "NOU"], m, "n", logy=(m == "decision_time"))
            axes[gi, mi].set_title(g, fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_entries(df, path, defenders=("GCS", "DDS", "MTDS", "RDS")):
    """New Fig. B (S7, LAYERED graphs, incomplete information): metrics against the number K of
    entries into sigma; row 1 equilibrium attacker, row 2 adaptive attacker. Filled marker:
    significant vs ODS."""
    d = select(df, "S7"); d = d[(d["graph"] == "LAYERED") & (~d["full"])]
    xs = sorted(d["n"].unique())
    fig, axes = plt.subplots(2, len(KEY), figsize=(3.0 * len(KEY), 5.4), squeeze=False)
    for ri, att in enumerate(("equilibrium", "best_response")):
        da = d[d["attacker"] == att]
        for mi, m in enumerate(KEY):
            _panel(axes[ri, mi], xs, da, ["ODS"] + [x for x in defenders if x in set(da["label"])], m, "n")
            axes[ri, mi].set_xlabel("K (entries into the target)")
            axes[ri, mi].set_xscale("log", base=2); axes[ri, mi].set_xticks(xs, [str(x) for x in xs])
            axes[ri, mi].set_title(f"{'equilibrium' if ri == 0 else 'adaptive'} attacker", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_entries_nou(df, path):
    """S7, full knowledge: ODS, ODS-LP and NOU [18] against K, with the metrics of Fig. D."""
    d = select(df, "S7"); d = d[(d["graph"] == "LAYERED") & (d["full"])]
    d = d.assign(label=d["label"].replace("ODS-full", "ODS"))
    metrics = ["decision_time"] + KEY
    xs = sorted(d["n"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 2.8), squeeze=False)
    for mi, m in enumerate(metrics):
        _panel(axes[0, mi], xs, d, ["ODS", "ODS-LP", "ODS-C", "NOU"], m, "n", logy=(m == "decision_time"))
        axes[0, mi].set_xlabel("K (entries into the target)")
        axes[0, mi].set_xscale("log", base=2); axes[0, mi].set_xticks(xs, [str(x) for x in xs])
        axes[0, mi].set_title("LAYERED, full knowledge", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_lanl(df, path):
    """Fig. E, LANL (complete information), one pair of rows per target. Columns: the four metrics
    against T for ODS and the baselines GCS, DDS, MTDS (row 1: equilibrium attacker, row 2: adaptive
    attacker), and the time per decision of the solution methods ODS, ODS-LP, ODS-C and NOU (row 1)."""
    d = df[df["graph"].str.startswith("LANL-")]                  # old runs ("LANL", former target) ignored
    targets = sorted(d["graph"].unique())
    ncol = len(KEY) + 1
    fig, axes = plt.subplots(2 * len(targets), ncol, figsize=(3.2 * ncol, 2.6 * 2 * len(targets)), squeeze=False)
    for ti, g in enumerate(targets):
        for ri, att in enumerate(("equilibrium", "best_response")):
            dg = d[(d["graph"] == g) & (d["attacker"] == att)]
            labels = ["ODS"] + X.FIXED                             # metrics: ODS vs the baselines only
            title = f"{g}, {'equilibrium' if ri == 0 else 'adaptive'} attacker"
            for mi, m in enumerate(KEY):
                _panel(axes[2 * ti + ri, mi], X.T_SWEEP, dg, labels, m, "T")
                axes[2 * ti + ri, mi].set_title(title, fontsize=8)
            ax = axes[2 * ti + ri, len(KEY)]
            if att == "equilibrium":                                # computation time
                tl = [x for x in ("ODS", "ODS-LP", "ODS-C", "NOU") if x in set(dg["label"])]
                _panel(ax, X.T_SWEEP, dg, tl, "decision_time", "T", logy=True)
                ax.set_title(f"{g}, time per decision", fontsize=8)
                ax.legend(fontsize=7)
            else:
                ax.axis("off")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------- table
def latex_table_rows(d, defenders, metrics=None) -> str:
    """LaTeX tabular for an already-selected set of runs (same layout as latex_table)."""
    metrics = [m for m in (metrics or TABLE) if m in d.columns and d[m].notna().any()]
    sym = {"^": r"$^{\blacktriangle}$", "v": r"$^{\blacktriangledown}$", "": ""}
    lines = [r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule",
             "Defender & " + " & ".join(LABEL[m] for m in metrics) + r" \\", r"\midrule"]
    for lab in ["ODS"] + defenders:
        cells = []
        for m in metrics:
            s = SCALE.get(m, 1)
            mean, half = _ci95(d[d["label"] == lab][m])
            mark = "" if lab == "ODS" else compare(d, lab, m)["mark"]
            cells.append("--" if np.isnan(mean) else f"{mean * s:.2f} $\\pm$ {half * s:.2f}{sym[mark]}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def latex_table(df, graph, scenario, defenders, T=X.T0, metrics=None) -> str:
    """LaTeX tabular: one row per defender, mean +- 95% CI, with the marks against ODS
    ($\\blacktriangle$ ODS better, $\\blacktriangledown$ ODS worse)."""
    d = select(df, scenario); d = d[(d["graph"] == graph) & (d["T"] == T)]
    metrics = [m for m in (metrics or TABLE) if m in d.columns and d[m].notna().any()]
    sym = {"^": r"$^{\blacktriangle}$", "v": r"$^{\blacktriangledown}$", "": ""}
    lines = [r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule",
             "Defender & " + " & ".join(LABEL[m] for m in metrics) + r" \\", r"\midrule"]
    for lab in ["ODS"] + defenders:
        cells = []
        for m in metrics:
            s = SCALE.get(m, 1)
            mean, half = _ci95(d[d["label"] == lab][m])
            mark = "" if lab == "ODS" else compare(d, lab, m)["mark"]
            cells.append("--" if np.isnan(mean) else f"{mean * s:.2f} $\\pm$ {half * s:.2f}{sym[mark]}")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)



def latex_operational_table(df, graphs, lanl, T=X.T0) -> str:
    """Operational impact of the isolations (Reviewer 2), equilibrium attacker, T = T0.
    Synthetic graphs: S2 (incomplete information) for ODS and the fixed heuristics, and S6 at
    |V| = N0 (complete information) for ODS-full and NOU. LANL: complete information.
    Columns: target reached (%), isolated nodes (number and % of |V|), wasted isolations
    (% of the isolations outside the attacker's true frontier, i.e., spent on nodes she could
    not attack in that period; 0 by construction under complete information), and connected hosts
    (% of the non-isolated hosts that remain in the largest weakly connected component at the
    end of the run: the effect of the isolations on the rest of the network)."""
    blocks = []
    for g in graphs:
        s2 = select(df, "S2"); s2 = s2[(s2["graph"] == g) & (s2["T"] == T)]
        s6 = select(df, "S6"); s6 = s6[(s6["graph"] == g) & (s6["n"] == X.N0) & (s6["T"] == T)]
        blocks.append((f"{g} ({X.N0})", s2, ["ODS"] + X.FIXED))
        blocks.append((f"{g} ({X.N0}), compl. info.", s6, ["ODS-full", "NOU"]))
    for g in lanl:
        d = df[(df["graph"] == g) & (df["attacker"] == "equilibrium") & (df["T"] == T)]
        blocks.append((g, d, ["ODS"] + X.FIXED + ["NOU"]))
    fmt = lambda m, h: "--" if np.isnan(m) else f"{m:.1f} $\\pm$ {h:.1f}"
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Graph & Defender & target reached (\%) & isolated nodes & isolated (\% of $|V|$) "
             r"& wasted isolations (\%) & connected hosts (\%) \\", r"\midrule"]
    for bi, (name, d, labels) in enumerate(blocks):
        labels = [l for l in labels if (d["label"] == l).any()]
        for li, lab in enumerate(labels):
            r = d[d["label"] == lab]
            n = r["n"].astype(float)
            iso = r["isolated"].astype(float)
            wasted = np.where(iso > 0, 100 * r["unnecessary"].astype(float) / iso.where(iso > 0, 1), np.nan)
            # hosts still connected to the main component, among those that were not isolated
            kept = 100 * r["connectivity"].astype(float) * n / (n - iso)
            pct = 100 * iso / n
            cells = [fmt(*_ci95(100 * r["target_reached"])), fmt(*_ci95(iso)),
                     f"{pct.mean():.2f}", fmt(*_ci95(wasted)), fmt(*_ci95(kept))]
            lines.append((name if li == 0 else "") + " & " + lab + " & " + " & ".join(cells) + r" \\")
        if bi < len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="results.csv [results_layered.csv]")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = load(args.csv)
    graphs = [g for g in ("BA", "WS") if g in set(df["graph"])]
    lanl = sorted(g for g in set(df["graph"]) if str(g).startswith("LANL-"))   # current targets only
    if "LAYERED" in set(df["graph"]):
        fig_entries(df, os.path.join(args.outdir, "figB0_entries_into_target.pdf"))
        fig_entries_nou(df, os.path.join(args.outdir, "figD0_entries_nou.pdf"))
    out = lambda f: os.path.join(args.outdir, f)
    fig_price(df, graphs, out("figA_price_incomplete_information.pdf"))
    fig_vs(df, graphs, "S2", "S3", X.FIXED, out("figB_ods_vs_fixed.pdf"))
    fig_vs(df, graphs, "S4", "S5", X.RANDOMIZED, out("figC_ods_vs_randomized.pdf"))
    fig_scalability(df, graphs, out("figD_scalability_nou.pdf"))
    if lanl:
        fig_lanl(df, out("figE_lanl.pdf"))
    with open(out("tables.tex"), "w") as f:
        for g in lanl:                                # LANL: per target and attacker, T = T0
            for att, defs in (("equilibrium", X.FIXED + ["NOU"]), ("best_response", X.FIXED)):
                sub = df[(df["graph"] == g) & (df["attacker"] == att) & (df["T"] == X.T0)]
                f.write(f"% {g}, {att} attacker (complete information)\n"
                        + latex_table_rows(sub, defs) + "\n\n")
        for g in graphs:
            scens = (("S2", X.FIXED), ("S3", X.FIXED), ("S4", X.RANDOMIZED), ("S5", X.RANDOMIZED))
            for scen, defs in scens:
                f.write(f"% {g}, {scen}\n" + latex_table(df, g, scen, defs) + "\n\n")
        if "LAYERED" in set(df["graph"]):
            d7 = select(df, "S7")
            for K in sorted(d7["n"].unique()):
                for att in ("equilibrium", "best_response"):
                    sub = d7[(d7["n"] == K) & (d7["attacker"] == att)]
                    f.write(f"% LAYERED, K = {K}, {att} attacker\n"
                            + latex_table(sub, "LAYERED", "S7", ["GCS", "GCS-R", "DDS", "MTDS", "RDS"]) + "\n\n")
    with open(out("table_operational.tex"), "w") as f:   # operational impact (Reviewer 2)
        f.write(latex_operational_table(df, graphs, lanl) + "\n")
    print("written to", args.outdir)


if __name__ == "__main__":
    main()