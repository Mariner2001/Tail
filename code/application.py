"""Application of Section 5 (oil and airlines) along the alpha-diagonal: Tables 3-5 and Figures 7-8.

Input: CSV of pseudo-observations with columns IAG, Ryanair, Brent, as written by prepare_data.py (any
continuous values work: ranks are recomputed).  Run:  python application.py pseudo_observaciones_1152.csv [output_folder]
Writes application_tables.csv, fig7_application_pairs.png and fig8_application_trivariate.png.
"""
import sys, math, pathlib, json
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtcf_lib as L

COLS = ["IAG", "Ryanair", "Brent"]
PAIRS = {"(IAG, Brent)": [0, 2], "(Ryanair, Brent)": [1, 2], "(IAG, Ryanair)": [0, 1]}
DIR2 = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
DIR3 = [(1, 1, 1), (-1, -1, -1), (-1, -1, 1), (1, 1, -1), (-1, 1, 1), (1, -1, 1), (-1, 1, -1), (1, -1, -1)]
T_CURVE = np.round(np.arange(0.01, 0.9901, 0.005), 4)
T_TABLE = np.array([0.05, 0.10, 0.25, 0.50, 0.75])

def analyse(U, B=1000, seed=20261206):
    """estimates and percentile bootstrap intervals (rows resampled, ranks recomputed)."""
    n = U.shape[0]
    tn = np.array([math.sqrt(n) / n, n ** 0.75 / n])           # k_n = sqrt(n), n^0.75
    grid = np.concatenate([T_CURVE, T_TABLE, tn])
    jobs = [(name, cols, a) for name, cols in PAIRS.items() for a in DIR2] + [("(IAG, Ryanair | Brent)", [0, 1, 2], a) for a in DIR3]
    est = {}; boot = {}
    for name, cols, a in jobs:
        est[(name, a)] = L.dtcf_hat_path(U[:, cols], a, [len(cols) - 1], grid)[0]
        boot[(name, a)] = np.empty((B, grid.size))
    rng = np.random.default_rng(seed)
    for b in range(B):
        idx = rng.integers(0, n, n)
        for name, cols, a in jobs:
            boot[(name, a)][b] = L.dtcf_hat_path(U[idx][:, cols], a, [len(cols) - 1], grid)[0]
    out = {}
    for (name, a), e in est.items():
        lo, hi = np.nanpercentile(boot[(name, a)], [2.5, 97.5], axis=0)
        d = len(a); m = T_CURVE.size; k = T_TABLE.size
        out[(name, a)] = dict(d=d, curve=e[:m], lo=lo[:m], hi=hi[:m],
                              table=e[m:m + k], table_lo=lo[m:m + k], table_hi=hi[m:m + k],
                              tail=e[m + k:], tail_lo=lo[m + k:], tail_hi=hi[m + k:])
    return out, tn

def tables(out, tn):
    rows = []
    for (name, a), r in out.items():
        indep_tab = T_TABLE ** (r["d"] - 1); indep_tail = tn ** (r["d"] - 1)
        row = {"vector": name, "alpha": a}
        for j, t in enumerate(T_TABLE):
            sig = (r["table_lo"][j] > indep_tab[j]) or (r["table_hi"][j] < indep_tab[j])
            row[f"t={t:g}"] = r["table"][j]; row[f"sig t={t:g}"] = sig; row[f"indep t={t:g}"] = indep_tab[j]
        lam_half = r["table"][list(T_TABLE).index(0.5)]
        d = r["d"]; row["beta"] = (2 ** (d - 1) * lam_half - 1) / (2 ** (d - 1) - 1)    # Proposition prop:blomqvist-dtcf
        for j, lab in enumerate(["sqrt(n)", "n^0.75"]):
            row[f"lam {lab}"] = r["tail"][j]; row[f"lo {lab}"] = r["tail_lo"][j]; row[f"hi {lab}"] = r["tail_hi"][j]
            row[f"indep {lab}"] = indep_tail[j]
        rows.append(row)
    return pd.DataFrame(rows)

def figures(out, outdir="."):
    """Figures 7 (pairs) and 8 (trivariate): estimate, pointwise 95% bootstrap band and independence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import make_figures as M                     # same figure style as Figures 1-6
    plt.rcParams.update(M.STYLE)
    outdir = pathlib.Path(outdir); tg = T_CURVE; IND = "#D55E00"
    def astr(a): return "(" + ",".join(str(x) for x in a) + ")"
    def ticks(ax):
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    def panel(ax, r, indep):
        ax.fill_between(tg, r["lo"], r["hi"], color="0.82", lw=0)
        ax.plot(tg, indep, color=IND, lw=1.0, ls=(0, (4, 2)))
        ax.plot(tg, r["curve"], color="k", lw=1.0)
        ax.axvline(0.5, color="0.6", lw=0.6, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ticks(ax)
    legend_items = ([Line2D([], [], color="k", lw=1.2), Patch(facecolor="0.82", edgecolor="none"),
                     Line2D([], [], color=IND, lw=1.0, ls=(0, (4, 2)))],
                    ["estimate", "95% bootstrap band", "independence"])
    # Figure 7: lambda_alpha^{1|2}(t^alpha) for the three pairs, conditioning on the second component
    fig, axes = plt.subplots(3, 4, figsize=(6.95, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.075, top=0.885, wspace=0.10, hspace=0.16)
    for i, name in enumerate(PAIRS):
        for j, a in enumerate(DIR2):
            ax = axes[i, j]; panel(ax, out[(name, a)], tg)
            if i == 0: ax.set_title(rf"$\alpha={astr(a)}$")
            if j == 0: ax.set_ylabel(name)
            if i == 2: ax.set_xlabel(r"$t$")
    fig.legend(*legend_items, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=2.2, columnspacing=1.6)
    fig.savefig(outdir / "fig7_application_pairs.png"); plt.close(fig)
    # Figure 8: lambda_alpha^{12|3}(t^alpha) of (IAG, Ryanair) given Brent, eight directions
    fig, axes = plt.subplots(2, 4, figsize=(6.84, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.11, top=0.84, wspace=0.10, hspace=0.30)
    for ax, a in zip(axes.ravel(), DIR3):
        panel(ax, out[("(IAG, Ryanair | Brent)", a)], tg ** 2)
        ax.set_title(rf"$\alpha={astr(a)}$")
    for ax in axes[1]: ax.set_xlabel(r"$t$")
    for ax in axes[:, 0]: ax.set_ylabel(r"$\widehat\lambda_{\alpha}^{12|3}(\mathbf{t}^{\alpha})$")
    fig.legend(*legend_items, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0), handlelength=2.2, columnspacing=1.6)
    fig.savefig(outdir / "fig8_application_trivariate.png"); plt.close(fig)

if __name__ == "__main__":
    U = pd.read_csv(sys.argv[1])[COLS].to_numpy(float)
    outdir = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "."); outdir.mkdir(parents=True, exist_ok=True)
    out, tn = analyse(U)
    tables(out, tn).to_csv(outdir / "application_tables.csv", index=False)
    figures(out, outdir)
