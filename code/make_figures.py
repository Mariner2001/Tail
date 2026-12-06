"""Figures 1-6 and Tables 1-2 of the revised paper (DTCF along the alpha-diagonal).

Run from any folder:  python make_figures.py [output_folder]
Needs numpy, scipy, pandas, matplotlib and dtcf_lib.py (same folder as this script).
"""
import sys, math, json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dtcf_lib as L

STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
         "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400,
         "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
         "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
         "axes.formatter.use_mathtext": True, "axes.unicode_minus": True}
FAM_COL = {"Clayton": "#0072B2", "Frank": "#E69F00", "Gumbel": "#009E73"}   # Okabe-Ito palette
FAMS = L.FAMILIES
P3 = [((-1, -1, 1), -0.2), ((1, -1, 1), -0.1), ((-1, -1, -1), 0.8), ((1, 1, 1), 0.6)]
P4 = [((1, 1, 1, 1), 0.4), ((-1, -1, -1, -1), 0.7), ((-1, 1, 1, 1), -0.13), ((-1, 1, -1, 1), -0.1)]
T_FINE = np.linspace(0.001, 0.999, 999)
T_GRID = np.round(np.arange(0.01, 0.9901, 0.005), 4)

def _letter(ax, s, dx=-0.13, dy=1.03):
    ax.text(dx, dy, rf"$\mathbf{{{s}}}$", transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
def _astr(alpha):
    return "(" + ",".join(str(a) for a in alpha) + ")"

def fig1():
    """Examples 1 and 2 along the alpha-diagonal (exact formulas)."""
    t = T_FINE; ramp = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 5))
    fig, axes = plt.subplots(1, 2, figsize=(6.78, 2.8))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.15, top=0.88, wspace=0.26)
    ax = axes[0]
    for th, c in zip([1.2, 1.5, 2.0, 3.0, 5.0], ramp):
        lam_b = (2 * t - 1 + (1 - t) ** (2 ** (1 / th))) / t          # U2 = 1 - U3
        ax.plot(t, lam_b, color=c, lw=1.4, label=rf"$\theta={th:g}$")
        ax.plot(t, t * lam_b, color=c, lw=1.1, ls=(0, (3, 2)))         # U2 independent
        ax.plot([0], [2 - 2 ** (1 / th)], "o", color=c, ms=3.5, clip_on=False, zorder=5)
    ax.plot([0], [0], "o", color=ramp[-1], ms=3.5, clip_on=False, zorder=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.16); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$\lambda_{\alpha}^{12|3}(\mathbf{t}^{\alpha})$")
    ax.set_title(r"Example 1, $\alpha=(1,-1,1)$")
    leg = ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2); ax.add_artist(leg)
    ax.legend([Line2D([], [], color="0.3", lw=1.4), Line2D([], [], color="0.3", lw=1.1, ls=(0, (3, 2)))],
              [r"$U_2=1-U_3$", r"$U_2\perp(U_1,U_3)$"], loc="upper center", ncol=2, handlelength=2.2,
              borderaxespad=0.1, columnspacing=1.2)
    _letter(ax, "a")
    ax = axes[1]
    for p, c in zip([0.0, 0.25, 0.5, 0.75, 1.0], ramp):
        ax.plot(t, p + (1 - p) * t, color=c, lw=1.4, label=rf"$p={p:g}$")
        ax.plot([0], [p], "o", color=c, ms=3.5, clip_on=False, zorder=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.16); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$\lambda_{\alpha}^{12|3}(\mathbf{t}^{\alpha})$")
    ax.set_title(r"Example 2, $\alpha=(1,-1,-1)$")
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
    _letter(ax, "b")
    return fig

def fig_calibrated(panels, d):
    """Clayton/Frank/Gumbel calibrated to a common beta^{+,alpha}_{d,C}; exact DTCF along t^alpha."""
    t = T_FINE
    fig, axes = plt.subplots(2, 2, figsize=(6.84, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.085, top=0.86, wspace=0.08, hspace=0.30)
    thetas = {}
    for ax, (alpha, b), lt in zip(axes.ravel(), panels, "abcd"):
        for fam in FAMS:
            th = L.calibrate(fam, alpha, b); thetas[(lt, fam)] = th
            ax.plot(t, L.dtcf_arch_path(fam, th, alpha, [d - 1], t), color=FAM_COL[fam], lw=1.4)
        ax.plot(t, t ** (d - 1), color="0.55", lw=1.0, ls=(0, (4, 2)))
        ax.axvline(0.5, color="0.6", lw=0.7, ls=":")
        ax.axhline(((2 ** (d - 1) - 1) * b + 1) / 2 ** (d - 1), color="0.6", lw=0.7, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(rf"$\alpha={_astr(alpha)}$,  $\beta^{{+,\alpha}}_{{{d},C}}={b:g}$")
        _letter(ax, lt, dx=-0.10 if lt in "bd" else -0.15)
    ylab = r"$\lambda_{\alpha}^{12|3}(\mathbf{t}^{\alpha})$" if d == 3 else r"$\lambda_{\alpha}^{123|4}(\mathbf{t}^{\alpha})$"
    for ax in axes[1]: ax.set_xlabel(r"$t$")
    for ax in axes[:, 0]: ax.set_ylabel(ylab)
    h = [Line2D([], [], color=FAM_COL[f], lw=1.4) for f in FAMS] + [Line2D([], [], color="0.55", lw=1.0, ls=(0, (4, 2)))]
    fig.legend(h, list(FAMS) + ["independence"], loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.0),
               handlelength=2.2, columnspacing=1.6)
    return fig, thetas

def simulate(seed=20261206, R=1000, n=1000):
    """one sample (n=1000) per family and panel of P4, then R replications for two scenarios."""
    rng = np.random.default_rng(seed)
    single = {}
    for alpha, b in P4:
        for fam in FAMS:
            th = L.calibrate(fam, alpha, b)
            X = L.r_arch(fam, th, n, 4, rng)
            single[(alpha, b, fam)] = (L.dtcf_hat_path(X, alpha, [3], T_GRID)[0],
                                       L.dtcf_arch_path(fam, th, alpha, [3], T_GRID))
    mc = {}
    for alpha, b in [((-1, 1, -1, 1), -0.1), ((-1, -1, -1, -1), 0.7)]:
        for fam in FAMS:
            th = L.calibrate(fam, alpha, b)
            true = L.dtcf_arch_path(fam, th, alpha, [3], T_GRID)
            ests = np.array([L.dtcf_hat_path(L.r_arch(fam, th, n, 4, rng), alpha, [3], T_GRID)[0] for _ in range(R)])
            mc[(alpha, b, fam)] = dict(var=ests.var(0, ddof=1), bias=ests.mean(0) - true,
                                       mse=np.mean((ests - true) ** 2, 0))
    return single, mc

def fig4(single):
    fig, axes = plt.subplots(2, 2, figsize=(6.84, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.085, top=0.86, wspace=0.08, hspace=0.30)
    for ax, (alpha, b), lt in zip(axes.ravel(), P4, "abcd"):
        for fam in FAMS:
            est, true = single[(alpha, b, fam)]
            ax.plot(T_GRID, true, color=FAM_COL[fam], lw=1.4)
            ax.plot(T_GRID, est, color=FAM_COL[fam], lw=0.9, ls=(0, (3, 1.5)))
        ax.axvline(0.5, color="0.6", lw=0.7, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(rf"$\alpha={_astr(alpha)}$,  $\beta^{{+,\alpha}}_{{4,C}}={b:g}$")
        _letter(ax, lt, dx=-0.10 if lt in "bd" else -0.15)
    for ax in axes[1]: ax.set_xlabel(r"$t$")
    for ax in axes[:, 0]: ax.set_ylabel(r"$\lambda_{\alpha}^{123|4}(\mathbf{t}^{\alpha})$")
    h = [Line2D([], [], color=FAM_COL[f], lw=1.4) for f in FAMS] + [Line2D([], [], color="0.3", lw=1.4), Line2D([], [], color="0.3", lw=0.9, ls=(0, (3, 1.5)))]
    fig.legend(h, list(FAMS) + ["exact", r"estimate ($n=1000$)"], loc="upper center", ncol=5,
               bbox_to_anchor=(0.54, 1.0), handlelength=2.2, columnspacing=1.3)
    return fig

def fig_mc(mc, alpha, b):
    fig, axes = plt.subplots(1, 3, figsize=(6.68, 2.45), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.19, top=0.80, wspace=0.42)
    for ax, key, ttl, lt in zip(axes, ("var", "bias", "mse"), ("Variance", "Bias", "MSE"), "abc"):
        for fam in FAMS:
            ax.plot(T_GRID, mc[(alpha, b, fam)][key], color=FAM_COL[fam], lw=1.1)
        if key == "bias": ax.axhline(0, color="0.6", lw=0.7, ls=":")
        ax.set_xlim(0, 1); ax.set_xlabel(r"$t$"); ax.set_title(ttl)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
        _letter(ax, lt, dx=-0.30)
    fig.legend([Line2D([], [], color=FAM_COL[f], lw=1.4) for f in FAMS], list(FAMS), loc="upper center",
               ncol=3, bbox_to_anchor=(0.54, 1.02), handlelength=2.2, columnspacing=1.6)
    return fig

def tables(n=50_000, R=500):
    """Tables 1-2: estimates of the coefficients of Examples 1 (theta = 2) and 2 (p = 0.5)."""
    seqs = [("log(n)", math.log(n)), ("sqrt(n)", math.sqrt(n)), ("n^0.75", n ** 0.75)]
    tn = np.array([k / n for _, k in seqs]); th, p = 2.0, 0.5
    lam_b = lambda t: (2 * t - 1 + (1 - t) ** (2 ** (1 / th))) / t
    cases = {"Ex2 p=0.5": ((1, -1, -1), lambda r: L.r_example2(p, n, r), lambda t: p + (1 - p) * t, p),
             "Ex1(a) theta=2": ((1, -1, 1), lambda r: L.r_example1(th, n, r, "a"), lambda t: t * lam_b(t), 0.0),
             "Ex1(b) theta=2": ((1, -1, 1), lambda r: L.r_example1(th, n, r, "b"), lam_b, 2 - 2 ** (1 / th))}
    rows = []
    for name, (alpha, sampler, true, limit) in cases.items():
        rng = np.random.default_rng(7)
        one, num, den = L.dtcf_hat_path(sampler(rng), alpha, [2], tn)
        reps = np.array([L.dtcf_hat_path(sampler(rng), alpha, [2], tn)[0] for _ in range(R)])
        for j, (sname, k) in enumerate(seqs):
            rows.append(dict(case=name, sequence=sname, k_n=k, t_n=tn[j], one_sample=one[j], num=int(num[j]),
                             den=int(den[j]), mc_mean=reps[:, j].mean(), mc_sd=reps[:, j].std(ddof=1),
                             mc_rmse=np.sqrt(np.mean((reps[:, j] - limit) ** 2)), true_at_tn=float(true(tn[j])),
                             limit=limit))
    return pd.DataFrame(rows)

def main(out="."):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    figs = {"fig1_examples.png": fig1()}
    f2, th3 = fig_calibrated(P3, 3); f3, th4 = fig_calibrated(P4, 4)
    figs.update({"fig2_dtcf_3d.png": f2, "fig3_dtcf_4d.png": f3})
    single, mc = simulate()
    figs.update({"fig4_estimated_dtcf.png": fig4(single),
                 "fig5_mc_mixed.png": fig_mc(mc, (-1, 1, -1, 1), -0.1),
                 "fig6_mc_lower.png": fig_mc(mc, (-1, -1, -1, -1), 0.7)})
    tab = tables(); tab.to_csv(out / "tables_tail_coefficients.csv", index=False)
    return figs, dict(theta3=th3, theta4=th4, single=single, mc=mc, tables=tab)

if __name__ == "__main__":
    figs, _ = main(sys.argv[1] if len(sys.argv) > 1 else ".")
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    for name, fig in figs.items():
        fig.savefig(out / name); plt.close(fig)
