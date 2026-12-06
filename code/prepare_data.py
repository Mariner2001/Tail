"""Pseudo-observations for Section 5 (oil and airlines) from the Yahoo Finance price files.

Run:  python prepare_data.py IAG.csv Ryanair.csv Brent.csv [output_folder]

Each input is a yfinance download (columns Adj Close, Close, High, Low, Open, Volume, with two extra
header rows).  Steps, as described in Section 5 of the paper:
  1. daily closing prices aligned on the trading days common to the three series, January 2022 to August 2026;
  2. daily log-returns (1153);
  3. AR(1)-GJR-GARCH(1,1) with Student t innovations for each series (package arch); standardised residuals
     (n = 1152, the autoregressive term uses up the first return);
  4. pseudo-observations rank / (n + 1);
  5. Ljung-Box tests with 10 lags on the standardised residuals and on their squares.
Writes pseudo_observaciones_1152.csv (with the dates) and ljung_box.csv.  Needs numpy, pandas, arch, statsmodels.
"""
import sys, pathlib
import numpy as np, pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

COLS = ["IAG", "Ryanair", "Brent"]
START, END = "2022-01-01", "2026-08-31"


def read_yahoo(path):
    return pd.read_csv(path, header=0, skiprows=[1, 2], index_col=0, parse_dates=True)["Close"]


def filter_series(r):
    """AR(1)-GJR-GARCH(1,1) with Student t innovations on percentage returns; standardised residuals."""
    am = arch_model(100 * r, mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)
    res = am.fit(disp="off", options={"maxiter": 2000})
    return (res.resid / res.conditional_volatility).dropna(), res


def main(paths, outdir="."):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    P = pd.concat({k: read_yahoo(p) for k, p in zip(COLS, paths)}, axis=1).dropna().loc[START:END]
    R = np.log(P).diff().dropna()
    Z, lb = {}, []
    for k in COLS:
        z, res = filter_series(R[k])
        Z[k] = z
        for name, x in (("residuals", z), ("squared residuals", z ** 2)):
            t = acorr_ljungbox(x, lags=[10], return_df=True)
            lb.append(dict(series=k, test=name, lags=10,
                           statistic=float(t["lb_stat"].iloc[0]), p_value=float(t["lb_pvalue"].iloc[0])))
    Z = pd.concat(Z, axis=1).dropna()
    U = Z.rank() / (len(Z) + 1)
    U.index.name = "Date"
    U.to_csv(outdir / f"pseudo_observaciones_{len(U)}.csv")
    lb = pd.DataFrame(lb)
    lb.to_csv(outdir / "ljung_box.csv", index=False)
    print(f"{len(R)} log-returns from {R.index[0].date()} to {R.index[-1].date()}; n = {len(U)} pseudo-observations")
    print(lb.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return U, lb


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage: python prepare_data.py IAG.csv Ryanair.csv Brent.csv [output_folder]")
    main(sys.argv[1:4], sys.argv[4] if len(sys.argv) > 4 else ".")
