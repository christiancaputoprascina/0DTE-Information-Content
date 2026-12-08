"""Step 17: the figures of the thesis, as PDF (for LaTeX) and PNG, built only from the CSV files
of the earlier steps, with no new estimates.

Before drawing a figure the script checks its data and, where it can, that they reproduce numbers
already saved (Mincer-Zarnowitz slopes, statistics of the log ratio, points of the smiles); if a
check fails the script stops. The list of figures is in FIGURES; besides those of the thesis it
holds the chart of the daily gamma results shown in the presentation.

Input:  CBOE/Data/07_daily_panel/, 10_surface_descriptives/, 13_daily_regressions/,
        14_daily_mz_robustness/, 16_intraday_robustness/
Output: CBOE/Data/17_figures/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA_DIR, EARLY_CLOSE_DATES, FOMC_DATES, output_dir

# Output folder.
OUTPUT_DIR = output_dir("17_figures")


# Figures of the thesis.
#
# One palette: blue = thesis source / regular sessions / morning; red = vendor source / April /
# close. The heat maps use a sequential scale from light blue to dark red with monotone lightness
# (readable in black and white too): red = high value.
from matplotlib.colors import LinearSegmentedColormap
BLUE, PURPLE, RED = "#1f4e79", "#7b4a9b", "#b2182b"
BR_SEQ = LinearSegmentedColormap.from_list(
    "blue_red_seq", ["#f0f5fa", "#b3cde8", "#7a9ed1", "#9a6bb0", "#bd3440", "#7a0b18"])

# The two gamma sources: key, label, colour and line style.
SOURCES = [("CBOE_gamma", "Vendor (Cboe) gamma", RED, "-"),
           ("Black76_gamma", "Black '76 gamma", BLUE, "--")]

# Plot settings shared by all the figures.
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def minutes_since_open(t: pd.Series) -> np.ndarray:
    """Minutes after 09:30 for HH:MM:SS times."""
    parts = t.str.split(":", expand=True).astype(int)
    return (parts[0] * 60 + parts[1] - (9 * 60 + 30)).to_numpy()


def time_axis(ax):
    """Session time axis in minutes from the open, with a label every 90 minutes."""
    ticks = [0, 90, 180, 270, 360]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["09:30", "11:00", "12:30", "14:00", "15:30"])
    ax.set_xlim(0, 390)
    ax.set_xlabel("Time of day (New York)")


def check_profile(p: pd.DataFrame):
    """Checks on the intraday gamma profile: the columns, 385 minutes for each source from 09:31 to
    15:55, and quartiles in order.
    """
    need = {"gamma_source", "quote_time", "n_days_h_oi", "h_oi_p25", "h_oi_median", "h_oi_p75",
            "n_days_h_vol", "h_vol_p25", "h_vol_median", "h_vol_p75"}
    missing = need - set(p.columns)
    assert not missing, f"missing columns: {missing}"
    counts = p.groupby("gamma_source").size().to_dict()
    assert counts == {"Black76_gamma": 385, "CBOE_gamma": 385}, counts
    assert p["quote_time"].min() == "09:31:00" and p["quote_time"].max() == "15:55:00"
    assert ((p["h_oi_p25"] <= p["h_oi_median"]) & (p["h_oi_median"] <= p["h_oi_p75"])).all()
    assert ((p["h_vol_p25"] <= p["h_vol_median"]) & (p["h_vol_median"] <= p["h_vol_p75"])).all()


def figure_b1(csv_dir: Path, out_dir: Path):
    """Figure B.1: median and interquartile range of H_OI and H_VOL by minute, for both gamma
    sources, with an inset on the H_OI medians of the last hour.
    """
    p = pd.read_csv(csv_dir / "10_gamma_time_profile_2025.csv", keep_default_na=False)
    check_profile(p)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, meas, title in [(axes[0], "h_oi", r"(a) $H^{OI}$ (open-interest-weighted)"),
                            (axes[1], "h_vol", r"(b) $H^{VOL}$ (volume-weighted)")]:
        g = {src: p[p["gamma_source"] == src].sort_values("quote_time") for src, *_ in SOURCES}
        x = minutes_since_open(g["Black76_gamma"]["quote_time"])
        b = g["Black76_gamma"]; c = g["CBOE_gamma"]
        ax.fill_between(x, b[f"{meas}_p25"], b[f"{meas}_p75"], color=BLUE, alpha=0.18, lw=0,
                        label="Black '76 gamma, interquartile range")
        ax.plot(x, c[f"{meas}_p25"], color=RED, lw=0.6, ls=":", label="Vendor (Cboe) gamma, interquartile range")
        ax.plot(x, c[f"{meas}_p75"], color=RED, lw=0.6, ls=":")
        ax.plot(x, b[f"{meas}_median"], color=BLUE, lw=1.2, ls="--", label="Black '76 gamma, median")
        ax.plot(x, c[f"{meas}_median"], color=RED, lw=1.0, ls="-", label="Vendor (Cboe) gamma, median")
        time_axis(ax)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, None)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        # Inset with the H_OI medians from 15:00 to 15:55.
        if meas == "h_oi":
            ins = ax.inset_axes([0.12, 0.48, 0.42, 0.42])
            sel = x >= 330
            ins.plot(x[sel], b[f"{meas}_median"].to_numpy()[sel], color=BLUE, lw=1.1, ls="--")
            ins.plot(x[sel], c[f"{meas}_median"].to_numpy()[sel], color=RED, lw=1.0)
            ins.set_xticks([330, 360, 385]); ins.set_xticklabels(["15:00", "15:30", "15:55"], fontsize=6)
            ins.tick_params(axis="y", labelsize=6)
            ins.set_title("medians, 15:00-15:55", fontsize=6, pad=2)
            for sp in ["top", "right"]:
                ins.spines[sp].set_visible(True)
    axes[0].set_ylabel("Herfindahl index across strikes")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"17_fig_B1_gamma_time_profile.{ext}", dpi=200)
    plt.close(fig)


# Moneyness buckets of z and their tick labels, the 10-minute grid (09:40-15:50), the titles of the
# representative sessions, the smile times with colour and marker, and the z range drawn.
BUCKETS = ["(-inf,-3]", "(-3,-2]", "(-2,-1]", "(-1,-0.5]", "(-0.5,0]",
           "(0,0.5]", "(0.5,1]", "(1,2]", "(2,3]", "(3,inf)"]
BUCKET_TICKS = ["z <= -3", "-3 to -2", "-2 to -1", "-1 to -0.5", "-0.5 to 0",
                "0 to 0.5", "0.5 to 1", "1 to 2", "2 to 3", "z > 3"]
GRID = [f"{h:02d}:{m:02d}:00" for h in range(9, 16) for m in range(0, 60, 10) if (9, 40) <= (h, m) <= (15, 50)]
ROLE_TITLES = {"median_RV": "median-RV session", "p90_RV": "90th-pct-RV session",
               "stress_2025_04_07": "stress session"}
SMILE_TIMES = [("09:40:00", BLUE, "o"), ("12:00:00", PURPLE, "s"), ("15:00:00", RED, "^")]
Z_RANGE = (-8.0, 5.0)


def need(df, cols, name):
    """Assert that df has all the columns, naming the table if it does not."""
    missing = set(cols) - set(df.columns)
    assert not missing, f"{name}: missing columns: {missing}"


def grid_axis(ax):
    """Grid axis with a label every hour from 10:00 to 15:00."""
    lab = ["10:00:00", "11:00:00", "12:00:00", "13:00:00", "14:00:00", "15:00:00"]
    ax.set_xticks([GRID.index(t) for t in lab])
    ax.set_xticklabels([t[:5] for t in lab])


def save(fig, out_dir, name, tight=True):
    """Save the figure as PDF and PNG, then close it."""
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight" if tight else None)
    plt.close(fig)


def figure_a1(csv_dir: Path, out_dir: Path):
    """Figure A.1: the smiles of the three representative sessions at 09:40, 12:00 and 15:00, with
    the ATM point marked. Returns how many strikes fall outside the z range drawn.
    """
    s = pd.read_csv(csv_dir / "10_smiles_representative_days_2025.csv", keep_default_na=False)
    need(s, ["quote_date", "day_role", "grid_time", "k", "iv", "z", "iv_atm", "option_type"], "smiles")
    assert set(s["day_role"]) == set(ROLE_TITLES), set(s["day_role"])
    assert set(s["grid_time"]) == {t for t, _, _ in SMILE_TIMES}
    assert not (((s["k"] < 0) & (s["option_type"] != "P")) | ((s["k"] > 0) & (s["option_type"] != "C"))).any()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6))
    # One panel per session: the smiles inside the z range, and the ATM implied volatility as a
    # cross at z = 0.
    n_out = 0
    for ax, role in zip(axes, ["median_RV", "p90_RV", "stress_2025_04_07"]):
        d = s[s["day_role"] == role]
        for t, col, mk in SMILE_TIMES:
            g = d[d["grid_time"] == t].sort_values("z")
            inside = g[(g["z"] >= Z_RANGE[0]) & (g["z"] <= Z_RANGE[1])]
            n_out += len(g) - len(inside)
            ax.plot(inside["z"], inside["iv"], color=col, lw=0.9, marker=mk, ms=2.2, label=t[:5])
            ax.plot([0], [g["iv_atm"].iloc[0]], marker="x", color=col, ms=5, mew=1.2)
        ax.set_xlim(*Z_RANGE)
        ax.axvline(0, color="grey", lw=0.4)
        ax.set_title(f"{ROLE_TITLES[role]}, {d['quote_date'].iloc[0]}", loc="left", fontsize=7.5)
        ax.set_xlabel("standardized moneyness z")
        ax.grid(lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Black '76 implied vol. (annualized)")
    axes[0].legend(frameon=False, title="time", title_fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, out_dir, "17_fig_A1_smiles_representative_days")
    return f"strikes outside z in {Z_RANGE}: {n_out} of {len(s)}"


def figure_a2(csv_dir: Path, out_dir: Path):
    """Figure A.2: ATM implied volatility by grid time, median and interquartile range, for April
    and for the other sessions.
    """
    a = pd.read_csv(csv_dir / "10_surface_agg_2025.csv", keep_default_na=False)
    need(a, ["sample", "grid_time", "iv_atm_p25", "iv_atm_median", "iv_atm_p75", "n_days"], "surface_agg")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(GRID))
    for smp, col, ls, lab in [("non_april", BLUE, "-", "non-April sessions"), ("april", RED, "--", "April sessions")]:
        g = a[a["sample"] == smp].set_index("grid_time").loc[GRID]
        ax.fill_between(x, g["iv_atm_p25"].astype(float), g["iv_atm_p75"].astype(float), color=col, alpha=0.15, lw=0)
        ax.plot(x, g["iv_atm_median"].astype(float), color=col, ls=ls, lw=1.2, label=f"{lab} (n = {int(g['n_days'].iloc[0])})")
    grid_axis(ax); ax.set_xlabel("Time of day (New York)")
    ax.set_ylabel("ATM implied vol. (annualized)"); ax.set_ylim(0, None)
    ax.legend(frameon=False); ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, out_dir, "17_fig_A2_iv_atm_by_time")


def figure_a3(csv_dir: Path, out_dir: Path):
    """Figure A.3: skew and curvature of the smile by grid time, median and interquartile range."""
    a = pd.read_csv(csv_dir / "10_surface_agg_2025.csv", keep_default_na=False)
    need(a, ["sample", "grid_time", "skew_p25", "skew_median", "skew_p75", "curvature_p25", "curvature_median", "curvature_p75"], "surface_agg")
    g = a[a["sample"] == "all"].set_index("grid_time").loc[GRID]
    x = np.arange(len(GRID))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for ax, v, title in [(axes[0], "skew", "(a) skew: IV(z=-1) - IV(z=+1)"),
                         (axes[1], "curvature", "(b) curvature: IV(z=-1) + IV(z=+1) - 2 IV_ATM")]:
        ax.fill_between(x, g[f"{v}_p25"].astype(float), g[f"{v}_p75"].astype(float), color=BLUE, alpha=0.15, lw=0)
        ax.plot(x, g[f"{v}_median"].astype(float), color=BLUE, lw=1.2)
        ax.axhline(0, color="grey", lw=0.4)
        grid_axis(ax); ax.set_xlabel("Time of day (New York)")
        ax.set_title(title, loc="left", fontsize=8); ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("implied vol. (annualized)")
    fig.tight_layout()
    save(fig, out_dir, "17_fig_A3_skew_curvature_by_time")


def moneyness_matrix(df, value, source=None):
    """A moneyness bucket x grid time matrix of one column, for one gamma source if given."""
    d = df if source is None else df[df["gamma_source"] == source]
    m = d.pivot(index="bucket", columns="grid_time", values=value)
    return m.reindex(index=BUCKETS, columns=GRID).astype(float).to_numpy()


def bucket_axis(ax):
    """Moneyness axis with the bucket labels."""
    ax.set_yticks(range(len(BUCKETS))); ax.set_yticklabels(BUCKET_TICKS, fontsize=7)
    ax.set_ylabel("standardized moneyness z")


def heat_pair(g, value, cbar_label, name, out_dir):
    """Two heat maps side by side, one per gamma source, on a common colour scale."""
    need(g, ["gamma_source", "grid_time", "bucket", value], "gamma_moneyness_agg")
    mats = {src: moneyness_matrix(g, value, src) for src in ["CBOE_gamma", "Black76_gamma"]}
    vmax = float(np.nanmax([np.nanmax(v) for v in mats.values()]))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True, constrained_layout=True)
    for ax, src, title in [(axes[0], "CBOE_gamma", "(a) Vendor (Cboe) gamma"),
                           (axes[1], "Black76_gamma", "(b) Black '76 gamma")]:
        im = ax.imshow(mats[src], aspect="auto", origin="lower", cmap=BR_SEQ, vmin=0, vmax=vmax,
                       interpolation="nearest")
        grid_axis(ax); ax.set_xlabel("Time of day (New York)")
        ax.set_title(title, loc="left", fontsize=8)
    bucket_axis(axes[0])
    cb = fig.colorbar(im, ax=list(axes), fraction=0.03, pad=0.02); cb.set_label(cbar_label, fontsize=7)
    save(fig, out_dir, name)


def figure_b2(csv_dir: Path, out_dir: Path):
    """Figure B.2: share of gamma x open interest by moneyness bucket and time."""
    g = pd.read_csv(csv_dir / "10_gamma_moneyness_agg_2025.csv", keep_default_na=False)
    heat_pair(g, "share_gamma_oi_median", "share of gamma x OI (median across sessions)",
              "17_fig_B2_gamma_oi_share_by_moneyness", out_dir)


def figure_b3(csv_dir: Path, out_dir: Path):
    """Figure B.3: share of gamma x volume by moneyness bucket and time."""
    g = pd.read_csv(csv_dir / "10_gamma_moneyness_agg_2025.csv", keep_default_na=False)
    heat_pair(g, "share_gamma_vol_median", "share of gamma x volume (median across sessions)",
              "17_fig_B3_gamma_vol_share_by_moneyness", out_dir)


def figure_c12(csv_dir: Path, out_dir: Path):
    """Figures C.1-C.2: median relative spread, and share of OTM strikes without a two-sided quote,
    by moneyness bucket and time.
    """
    from matplotlib.colors import LogNorm
    l = pd.read_csv(csv_dir / "10_liquidity_agg_2025.csv", keep_default_na=False)
    need(l, ["grid_time", "bucket", "rel_spread_median", "availability_median"], "liquidity_agg")
    rs, av = moneyness_matrix(l, "rel_spread_median"), moneyness_matrix(l, "availability_median")
    assert np.nanmin(av) >= 0 and np.nanmax(av) <= 1
    missing_quote = 1.0 - av  # red = less liquid in both panels
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True, constrained_layout=True)
    im0 = axes[0].imshow(rs, aspect="auto", origin="lower", cmap=BR_SEQ, norm=LogNorm(vmin=0.01, vmax=0.7),
                         interpolation="nearest")
    im1 = axes[1].imshow(missing_quote, aspect="auto", origin="lower", cmap=BR_SEQ, vmin=0, vmax=1,
                         interpolation="nearest")
    for ax, title in [(axes[0], "(a) median relative spread, two-sided quotes"),
                      (axes[1], "(b) share of listed OTM strikes without a two-sided quote")]:
        grid_axis(ax); ax.set_xlabel("Time of day (New York)"); ax.set_title(title, loc="left", fontsize=8)
    bucket_axis(axes[0])
    c0 = fig.colorbar(im0, ax=axes[0], fraction=0.06, pad=0.03); c0.set_label("(ask - bid) / mid", fontsize=7)
    c0.ax.tick_params(labelsize=7)
    c1 = fig.colorbar(im1, ax=axes[1], fraction=0.06, pad=0.03); c1.set_label("1 - availability", fontsize=7)
    c1.ax.tick_params(labelsize=7)
    save(fig, out_dir, "17_fig_C12_liquidity_by_moneyness")


def figure_b4(csv_dir: Path, out_dir: Path):
    """Figure B.4: vendor against Black '76, by z bucket and minute. A diverging scale, because the
    ratio has a neutral point at 1: blue = vendor below, red = vendor above. Panel (c) shows the IV
    of the ITM contracts.
    """
    from matplotlib.colors import TwoSlopeNorm
    a = pd.read_csv(csv_dir / "10_vendor_vs_own_agg_2025.csv", keep_default_na=False)
    need(a, ["side", "grid_time", "bucket", "iv_ratio_median_median", "exposure_ratio_median"], "vendor_vs_own_agg")
    panels = [(moneyness_matrix(a[a["side"] == "all"], "exposure_ratio_median"),
               "(a) gamma x OI, all contracts"),
              (moneyness_matrix(a[a["side"] == "otm"], "iv_ratio_median_median"),
               "(b) implied vol., OTM contracts"),
              (moneyness_matrix(a[a["side"] == "itm"], "iv_ratio_median_median"),
               "(c) implied vol., ITM contracts")]
    br_div = LinearSegmentedColormap.from_list("blue_white_red", [BLUE, "#f7f7f7", RED])
    br_div.set_bad("#9e9e9e")  # cells without data: grey, distinct from white (= 1)
    # A scale symmetric in logs around 1, at least +-2% and at most a factor of 2.
    allv = np.concatenate([m[np.isfinite(m) & (m > 0)] for m, _ in panels])
    hi = float(np.exp(min(max(np.max(np.abs(np.log(allv))), np.log(1.02)), np.log(2.0))))
    norm = TwoSlopeNorm(vmin=1.0 / hi, vcenter=1.0, vmax=hi)  # same scale in the three panels
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True, constrained_layout=True)
    for ax, (m, title) in zip(axes, panels):
        im = ax.imshow(m, aspect="auto", origin="lower", cmap=br_div, norm=norm, interpolation="nearest")
        grid_axis(ax); ax.set_xlabel("Time of day (New York)"); ax.set_title(title, loc="left", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.5)
    bucket_axis(axes[0])
    cb = fig.colorbar(im, ax=list(axes), fraction=0.03, pad=0.02)
    cb.set_label("Vendor / Black '76, median across sessions", fontsize=7); cb.ax.tick_params(labelsize=7)
    save(fig, out_dir, "17_fig_B4_vendor_vs_thesis_by_moneyness")


# Figures of the results.
#
# The three regimes: label in the data, label in the figure, colour.
REGIMES = [("calmo", "calm", BLUE), ("intermedio", "intermediate", PURPLE), ("agitato", "agitated", RED)]


def figure_mz(csv_dir: Path, out_dir: Path):
    """Figure R1: realized against session implied variance, by regime. The regime (terciles of the
    mean RV_t of the five previous sessions) is recomputed and must reproduce the Mincer-Zarnowitz
    slopes of 14_Daily_MZ_robustness.py, otherwise the figure is not written.
    """
    d = pd.read_csv(csv_dir / "07_daily_regression_panel_2025.csv", keep_default_na=False)
    need(d, ["quote_date", "RV_t", "MFIV_session_t"], "daily panel")
    mz_path = DATA_DIR / "14_daily_mz_robustness" / "14_regime_and_rv5_robustness_mincer_zarnowitz.csv"
    mz = pd.read_csv(mz_path, keep_default_na=False)
    need(mz, ["sample", "form", "n", "slope"], "mincer_zarnowitz")
    for c in ["RV_t", "MFIV_session_t"]:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    d = d.sort_values("quote_date").reset_index(drop=True)
    # Regime: terciles of the mean RV_t of the five previous sessions.
    d["regime"] = pd.qcut(d["RV_t"].rolling(5).mean().shift(1), 3, labels=[r for r, _, _ in REGIMES])
    # Cross-check: the slopes by regime must match the file.
    for r, _, _ in REGIMES:
        s = d[d["regime"] == r]
        for form in ["levels", "log"]:
            x, y = s["MFIV_session_t"], s["RV_t"]
            if form == "log":
                x, y = np.log(x), np.log(y)
            b = np.polyfit(x, y, 1)[0]
            row = mz[(mz["sample"] == r) & (mz["form"] == form)].iloc[0]
            assert len(s) == int(row["n"]), f"regime {r}: {len(s)} days, file {row['n']}"
            assert abs(b - float(row["slope"])) < 1e-6, f"regime {r} {form}: slope {b} against {row['slope']}"
    full = mz[(mz["sample"] == "intero") & (mz["form"] == "log")].iloc[0]
    b1, b0 = np.polyfit(np.log(d["MFIV_session_t"]), np.log(d["RV_t"]), 1)
    assert abs(b1 - float(full["slope"])) < 1e-6
    april = d["quote_date"].str[5:7] == "04"

    # Scatter on log scales, with the 45-degree line, the full-sample log fit, and April marked.
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lo = float(min(d["MFIV_session_t"].min(), d["RV_t"].min())) * 0.8
    hi = float(max(d["MFIV_session_t"].max(), d["RV_t"].max())) * 1.25
    g = np.array([lo, hi])
    ax.plot(g, g, color="grey", lw=0.8, ls="--", label="45-degree line")
    ax.plot(g, np.exp(b0) * g ** b1, color="black", lw=1.0,
            label=f"log fit, full sample (slope {float(full['slope']):.2f})")
    none = d["regime"].isna()
    ax.scatter(d.loc[none, "MFIV_session_t"], d.loc[none, "RV_t"], s=10, color="#9e9e9e",
               label="first five sessions (no regime)")
    for r, lab, col in REGIMES:
        slope = float(mz[(mz["sample"] == r) & (mz["form"] == "log")]["slope"].iloc[0])
        sel = (d["regime"] == r) & ~april
        ax.scatter(d.loc[sel, "MFIV_session_t"], d.loc[sel, "RV_t"], s=12, color=col, alpha=0.85,
                   label=f"{lab} regime (log slope {slope:.2f})")
    ax.scatter(d.loc[april, "MFIV_session_t"], d.loc[april, "RV_t"], s=22, facecolors="none",
               edgecolors=RED, linewidths=0.9, marker="^", label="April 2025 (agitated regime)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("implied variance of the session, MFIV$^{ses}$ (log scale)")
    ax.set_ylabel("realized variance of the session, RV (log scale)")
    ax.grid(lw=0.3, alpha=0.5, which="major")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, out_dir, "17_fig_R1_realized_vs_implied_by_regime")
    return f"regimes reproduced: slopes equal to the file; April {int(april.sum())} sessions"


def figure_effects(csv_dir: Path, out_dir: Path):
    """Figure R2: effects of H_OI and H_VOL per standard deviation, by intraday horizon. Colour =
    gamma source (red vendor, blue thesis); filled = MFIV^ann, hollow = total MFIV. Levels and logs
    share the vertical scale within a row, because comparing the widths of the intervals is the
    point of the figure.
    """
    e = pd.read_csv(csv_dir / "16_gamma_effect_size_ci.csv", keep_default_na=False)
    need(e, ["design", "form", "regressor", "source", "horizon", "term", "effect_pct",
             "ci_low_pct", "ci_high_pct"], "gamma_effect_size_ci")
    e = e[e["design"] == "intraday"].copy()
    for c in ["horizon", "effect_pct", "ci_low_pct", "ci_high_pct"]:
        e[c] = pd.to_numeric(e[c])
    assert len(e) == 64, len(e)
    assert ((e["ci_low_pct"] <= e["effect_pct"]) & (e["effect_pct"] <= e["ci_high_pct"])).all()
    key = ["form", "regressor", "source", "horizon", "term"]
    assert not e.duplicated(key).any()
    horizons = [5.0, 15.0, 30.0, 60.0]
    # Source, regressor and horizontal offset of each series.
    combos = [("cboe", "MFIV_ann", -0.21), ("indep", "MFIV_ann", -0.07), ("cboe", "MFIV", 0.07), ("indep", "MFIV", 0.21)]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8), sharey="row", sharex=True)
    for i, term in enumerate(["H_OI", "H_VOL"]):
        for j, form in enumerate(["levels", "log"]):
            ax = axes[i, j]
            ax.axhline(0, color="grey", lw=0.6)
            for src, reg, off in combos:
                col = RED if src == "cboe" else BLUE
                sub = e[(e["term"] == term) & (e["form"] == form) & (e["source"] == src) & (e["regressor"] == reg)]
                sub = sub.set_index("horizon").loc[horizons]
                x = np.arange(len(horizons)) + off
                ax.errorbar(x, sub["effect_pct"], yerr=[sub["effect_pct"] - sub["ci_low_pct"], sub["ci_high_pct"] - sub["effect_pct"]],
                            fmt="o", ms=3.5, color=col, mfc=col if reg == "MFIV_ann" else "white", mec=col,
                            elinewidth=0.9, capsize=1.5,
                             label=("Vendor (Cboe)" if src == "cboe" else "Black '76") + " gamma, "
                                  + ("MFIV$^{ann}$" if reg == "MFIV_ann" else "total MFIV"))
            ax.set_xticks(range(len(horizons))); ax.set_xticklabels([f"{int(h)}" for h in horizons])
            ax.grid(axis="y", lw=0.3, alpha=0.5)
            tname = "$H^{OI}$" if term == "H_OI" else "$H^{VOL}$"
            ax.set_title(f"{tname}, {'levels (primary form)' if form == 'levels' else 'log (robustness form)'}",
                         loc="left", fontsize=8)
            if i == 1:
                ax.set_xlabel("forward horizon h (minutes)")
            if j == 0:
                ax.set_ylabel("effect per within-effects s.d. (%)", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, out_dir, "17_fig_R2_convexity_effects_by_horizon")


def figure_daily_gamma(csv_dir: Path, out_dir: Path):
    """Chart of the presentation, not in the thesis: effects per standard deviation across sessions
    of H_OI and H_VOL in the daily regressions, alone (A3, A4) and together (A5), on the full
    sample (filled) and without April (hollow), in levels and in logs; regressor MFIV_d, 95%
    Newey-West intervals. Same visual grammar as Figure 5.4, sized for the slide.
    """
    e = pd.read_csv(csv_dir / "13_daily_hvol_only_2025.csv", keep_default_na=False)
    need(e, ["specification", "regressor", "form", "gamma_source", "sample", "term", "effect_pct_per_sd",
             "ci95_low_pct", "ci95_high_pct"], "daily_hvol_only")
    e = e[(e["regressor"] == "MFIV_t") & e["term"].isin(["H_OI", "H_VOL"])].copy()
    for c in ["effect_pct_per_sd", "ci95_low_pct", "ci95_high_pct"]:
        e[c] = pd.to_numeric(e[c])
    assert len(e) == 32, len(e)
    assert ((e["ci95_low_pct"] <= e["effect_pct_per_sd"]) & (e["effect_pct_per_sd"] <= e["ci95_high_pct"])).all()
    key = ["specification", "form", "gamma_source", "sample", "term"]
    assert not e.duplicated(key).any()
    v = e.set_index(key)["effect_pct_per_sd"]
    # Numbers of Table 5.1 of the thesis.
    for k, expected in {("A4", "levels", "vendor", "full", "H_VOL"): 36.1, ("A4", "levels", "vendor", "no_april", "H_VOL"): -16.7,
                        ("A4", "log", "vendor", "full", "H_VOL"): -22.9, ("A5", "levels", "vendor", "full", "H_VOL"): 39.1,
                        ("A5", "levels", "vendor", "no_april", "H_VOL"): -17.3, ("A5", "log", "vendor", "full", "H_VOL"): -22.7}.items():
        assert round(float(v[k]), 1) == expected, (k, v[k])
    # On the full sample they match the daily rows of 16_gamma_effect_size_ci.csv.
    g = pd.read_csv(DATA_DIR / "16_intraday_robustness" / "16_gamma_effect_size_ci.csv", keep_default_na=False)
    g = g[g["design"] == "giornaliero"]
    for _, r in g.iterrows():
        spec = {"A5:H_OI": "A3", "A6:H_OI": "A5", "A6:H_VOL": "A5"}[r["term"]]  # internal numbering of step 16
        k = (spec, r["form"], "vendor" if r["source"] == "CBOE" else "black76", "full", r["term"].split(":")[1])
        assert abs(float(v[k]) - float(r["effect_pct"])) < 1e-6, k
    # Width of the slide's text area (4.8 inches) and 6-point text; markers and line widths are
    # those of Figure 5.4, which enters the slide scaled by 0.553.
    S, W = 0.553, 4.8
    rc = {"font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6, "xtick.labelsize": 6,
          "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.8 * S,
          "xtick.major.width": 0.8 * S, "ytick.major.width": 0.8 * S, "xtick.major.size": 3.5 * S,
          "ytick.major.size": 3.5 * S, "lines.markeredgewidth": 1.0 * S}
    # Source, sample and horizontal offset of each series.
    combos = [("vendor", "full", -0.21), ("black76", "full", -0.07), ("vendor", "no_april", 0.07), ("black76", "no_april", 0.21)]
    panels = 6.6 / (W / S)  # share of the width for the panels, as in Figure 5.4
    # Two rows (H_OI, H_VOL) by two columns (levels, logs), with the legend to the right of the
    # panels.
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(W, 2.32), sharey="row", sharex=True)
        for i, term in enumerate(["H_OI", "H_VOL"]):
            alone = "A3" if term == "H_OI" else "A4"
            for j, form in enumerate(["levels", "log"]):
                ax = axes[i, j]
                ax.axhline(0, color="grey", lw=0.6 * S)
                for src, samp, off in combos:
                    col = RED if src == "vendor" else BLUE
                    pts = [e[(e["specification"] == sp) & (e["form"] == form) & (e["gamma_source"] == src)
                             & (e["sample"] == samp) & (e["term"] == term)].iloc[0] for sp in (alone, "A5")]
                    y = np.array([float(p["effect_pct_per_sd"]) for p in pts])
                    lo = np.array([float(p["ci95_low_pct"]) for p in pts]); hi = np.array([float(p["ci95_high_pct"]) for p in pts])
                    ax.errorbar(np.arange(2) + off, y, yerr=[y - lo, hi - y], fmt="o", ms=3.5 * S, color=col,
                                mfc=col if samp == "full" else "white", mec=col, elinewidth=0.9 * S, capsize=1.5 * S,
                                label=("Vendor (Cboe)" if src == "vendor" else "Black '76") + " gamma,\n"
                                      + ("full sample" if samp == "full" else "without April"))
                ax.set_xticks([0, 1]); ax.set_xticklabels(["index alone\n(A3, A4)", "both indices\n(A5)"])
                ax.set_xlim(-0.5, 1.5)
                ax.grid(axis="y", lw=0.3 * S, alpha=0.5)
                ax.tick_params(pad=1.5)
                tname = "$H^{OI}_d$" if term == "H_OI" else "$H^{VOL}_d$"
                ax.set_title(f"{tname}, {'levels (primary form)' if form == 'levels' else 'log (robustness form)'}", pad=2)
                if j == 0:
                    ax.set_ylabel("effect per s.d.\nacross sessions (%)")
                ax.set_yticks([-10, 0, 10, 20] if term == "H_OI" else [-30, 0, 30, 60])
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="center left", bbox_to_anchor=(panels, 0.5), ncol=1, frameon=False,
                   handlelength=1.1, handletextpad=0.35, labelspacing=0.9, borderaxespad=0.0)
        fig.tight_layout(rect=(0, 0, panels, 1))
        save(fig, out_dir, "17_fig_daily_gamma_effects", tight=False)


def figure_s1(csv_dir: Path, out_dir: Path):
    """Figure S1: the 0DTE implied volatility surface, median across the 247 regular sessions, by
    node of standardized moneyness z and grid minute. (a) level: annualized IV, sequential scale
    (red = high). (b) shape: IV(z) / IV_ATM, diverging scale centred at 1 (as in B4). Cells with a
    value in fewer than half of the sessions (coverage_ok false) are grey.
    """
    from matplotlib.colors import TwoSlopeNorm
    a = pd.read_csv(csv_dir / "10_iv_surface_by_z_agg_2025.csv", keep_default_na=False)
    need(a, ["sample", "grid_time", "z", "n_sessions", "n_days", "coverage_ok",
             "iv_median", "iv_rel_median"], "iv_surface_by_z_agg")
    g = a[a["sample"] == "all"].copy()
    g["z"] = pd.to_numeric(g["z"]).round(2)
    zs = sorted(g["z"].unique())
    assert zs[0] == Z_RANGE[0] and zs[-1] == Z_RANGE[1], zs
    assert set(g["grid_time"]) == set(GRID), "grid minutes differ from the 38 expected"
    assert len(g) == len(zs) * 38, len(g)
    ok = g["coverage_ok"].astype(str).str.strip().str.lower() == "true"
    n_sessions = int(pd.to_numeric(g["n_sessions"]).iloc[0])
    # Values only where coverage_ok, as z x minute matrices; the shape must be exactly 1 at z = 0.
    mats = {}
    for v in ["iv_median", "iv_rel_median"]:
        x = pd.to_numeric(g[v], errors="coerce").where(ok)
        m = g.assign(_v=x).pivot(index="z", columns="grid_time", values="_v")
        mats[v] = m.reindex(index=zs, columns=GRID).astype(float).to_numpy()
    z0 = zs.index(0.0)
    rel0 = mats["iv_rel_median"][z0]
    assert np.all(np.abs(rel0[np.isfinite(rel0)] - 1.0) < 1e-9), "IV / IV_ATM at z = 0 differs from 1"

    # Sequential scale for the level and diverging scale for the shape, grey for the cells not
    # shown; the shape scale is symmetric in logs around 1, at least +-2% and at most a factor of
    # 3.
    seq = BR_SEQ.copy(); seq.set_bad("#9e9e9e")
    div = LinearSegmentedColormap.from_list("blue_white_red", [BLUE, "#f7f7f7", RED])
    div.set_bad("#9e9e9e")
    lv = mats["iv_median"]
    rl = mats["iv_rel_median"]
    good = rl[np.isfinite(rl) & (rl > 0)]
    hi = float(np.exp(min(max(np.max(np.abs(np.log(good))), np.log(1.02)), np.log(3.0))))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True, constrained_layout=True)
    im0 = axes[0].imshow(lv, aspect="auto", origin="lower", cmap=seq, interpolation="nearest",
                         vmin=float(np.nanmin(lv)), vmax=float(np.nanmax(lv)))
    im1 = axes[1].imshow(rl, aspect="auto", origin="lower", cmap=div, interpolation="nearest",
                         norm=TwoSlopeNorm(vmin=1.0 / hi, vcenter=1.0, vmax=hi))
    for ax, title in [(axes[0], "(a) median implied vol. (annualized)"),
                      (axes[1], "(b) median IV / IV_ATM (shape)")]:
        grid_axis(ax); ax.set_xlabel("Time of day (New York)")
        ax.set_title(title, loc="left", fontsize=8)
        ax.axhline(z0, color="black", lw=0.3, alpha=0.6)
    ticks = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0]
    axes[0].set_yticks([zs.index(t) for t in ticks])
    axes[0].set_yticklabels([f"{t:+.0f}" if t != 0 else "0" for t in ticks])
    axes[0].set_ylabel("standardized moneyness z")
    c0 = fig.colorbar(im0, ax=axes[0], fraction=0.06, pad=0.03)
    c0.set_label("Black '76 implied vol.", fontsize=7); c0.ax.tick_params(labelsize=7)
    c1 = fig.colorbar(im1, ax=axes[1], fraction=0.06, pad=0.03)
    c1.set_label("IV / IV_ATM", fontsize=7); c1.ax.tick_params(labelsize=7)
    save(fig, out_dir, "17_fig_S1_iv_surface_by_z_and_time")
    return (f"cells shown {int(ok.sum())} of {len(g)} (value in at least half of the "
            f"{n_sessions} sessions)")


# 3D surfaces, one figure per surface. S2: three A1 sessions x three thirds of the day, each with
# its own smile; S2D: the same sessions over the whole day; S3: the median surface over the 247
# regular sessions. S2 and S2D go through the actual strikes, S3 uses the z nodes.
S_WINDOWS = [  # the terciles of the day used in the thesis
    ("1_open", "09:40-11:30", "09:40:00", "11:30:00", "09:40:00"),
    ("2_midday", "11:40-13:40", "11:40:00", "13:40:00", "12:00:00"),
    ("3_close", "13:50-15:50", "13:50:00", "15:50:00", "15:00:00"),
]
S_ROLES = ["median_RV", "p90_RV", "stress_2025_04_07"]
SMILE_COLOR = {t: col for t, col, _ in SMILE_TIMES}


def _minutes(t: str) -> int:
    """Minutes after 09:30 for one HH:MM:SS time."""
    h, m, _ = map(int, t.split(":"))
    return h * 60 + m - (9 * 60 + 30)


def _window_grid(start: str, end: str):
    """The grid times from start to end."""
    return [t for t in GRID if start <= t <= end]


# Frame of the 3D surfaces: same size and position in every file (no "tight" cropping); each
# surface has its own vertical scale.
SURF_FIGSIZE = (5.8, 4.3)  # inches
SURF_AX_RECT = [-0.07, 0.0, 1.0, 1.0]  # 3D box in figure coordinates
SURF_ZOOM = 1.03
SURF_ZLABEL_XY = (0.905, 0.56)  # label of the vertical axis, figure coordinates
SURF_LEGEND_Y = 0.985


def _surface_axes(ax, zs, times, z_lo, z_hi):
    """Limits, ticks, labels and view of a 3D surface plot."""
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    ax.set_xlim(zs[0], zs[-1])
    ax.set_ylim(_minutes(times[0]), _minutes(times[-1]))
    pad = 0.02 * (z_hi - z_lo) if z_hi > z_lo else 0.01
    ax.set_zlim(z_lo - pad, z_hi + pad)
    ax.set_xticks([-8, -6, -4, -2, 0, 2, 4])
    ticks = [t for t in times if t[3:5] in ("00", "30")]
    if len(ticks) > 7:  # whole day: one label per hour
        ticks = [t for t in ticks if t[3:5] == "00"]
    ax.set_yticks([_minutes(t) for t in ticks])
    ax.set_yticklabels([t[:5] for t in ticks])
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(labelsize=7, pad=0)
    ax.set_xlabel("standardized moneyness z", fontsize=8, labelpad=2)
    ax.set_ylabel("time of day (New York)", fontsize=8, labelpad=4)
    # Label of the vertical axis in 2D coordinates: the 3D one (set_zlabel) ends up outside the
    # saved frame with this view.
    ax.figure.text(SURF_ZLABEL_XY[0], SURF_ZLABEL_XY[1], "implied vol. (annualized)",
                   rotation=90, fontsize=8, va="center", ha="left")
    ax.view_init(elev=24, azim=-58)
    try:  # zoom exists from matplotlib 3.6
        ax.set_box_aspect((1.3, 1.0, 0.8), zoom=SURF_ZOOM)
    except TypeError:
        ax.set_box_aspect((1.3, 1.0, 0.8))
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((1, 1, 1, 0)); pane.set_edgecolor((0.8, 0.8, 0.8, 1))


def _draw_surface(ax, zs, times, Z, norm):
    """Draw the surface as quadrilaterals ONLY where all four corners have a value: no missing cell
    is filled or interpolated, and the result does not depend on how the matplotlib version treats
    NaN in plot_surface. Returns the cells drawn and the cells in all.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ys = np.array([_minutes(t) for t in times], dtype=float)
    polys, cols = [], []
    for i in range(len(zs) - 1):
        for j in range(len(ys) - 1):
            v = Z[i:i + 2, j:j + 2]
            if not np.all(np.isfinite(v)):
                continue
            polys.append([(zs[i], ys[j], v[0, 0]), (zs[i], ys[j + 1], v[0, 1]),
                          (zs[i + 1], ys[j + 1], v[1, 1]), (zs[i + 1], ys[j], v[1, 0])])
            cols.append(BR_SEQ(norm(float(v.mean()))))
    coll = Poly3DCollection(polys, facecolors=cols, edgecolors=(0.25, 0.25, 0.25, 0.3), linewidths=0.2)
    ax.add_collection3d(coll)
    return len(polys), (len(zs) - 1) * (len(ys) - 1)


def _smile_line(ax, zs, times, Z, t, label_fmt):
    """One smile drawn on the surface at grid time t, from the surface nodes."""
    j = times.index(t)
    ok = np.isfinite(Z[:, j])
    ax.plot(np.asarray(zs)[ok], np.full(int(ok.sum()), _minutes(t)), Z[ok, j],
            color=SMILE_COLOR[t], lw=1.8, zorder=10, label=label_fmt.format(t=t[:5]))


def _matrix(df, value, times):
    """A z x grid time matrix of one column, with the z values in order."""
    m = df.pivot(index="z", columns="grid_time", values=value)
    zs = sorted(m.index)
    return zs, m.reindex(index=zs, columns=times).astype(float).to_numpy()


def _one_surface(zs, times, Z, smile_times, title, name, out_dir,
                 label_fmt="smile at {t}",
                 footer="cells with no usable strike left empty.", exact_lines=None):
    """One 3D surface figure from a z x time matrix, with the smiles at smile_times. exact_lines:
    {grid_time: (z, iv)} with the points of figure A1; if given, the smile lines use those points
    instead of the surface nodes. Returns a note on the cells drawn.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers the 3d projection)
    from matplotlib.colors import Normalize
    if not np.isfinite(Z).any():
        return f"{name}: no values, figure not written"
    # Colour and vertical scale from the surface and the smile lines.
    lo, hi = float(np.nanmin(Z)), float(np.nanmax(Z))
    if exact_lines:
        for t in smile_times:
            if t in exact_lines and len(exact_lines[t][1]):
                lo = min(lo, float(np.min(exact_lines[t][1])))
                hi = max(hi, float(np.max(exact_lines[t][1])))
    fig = plt.figure(figsize=SURF_FIGSIZE)
    ax = fig.add_axes(SURF_AX_RECT, projection="3d")
    n, n_all = _draw_surface(ax, zs, times, Z, Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1e-9))
    for t in smile_times:
        if t not in times:
            continue
        if exact_lines and t in exact_lines:
            zz, vv = exact_lines[t]
            ax.plot(zz, np.full(len(zz), _minutes(t)), vv, color=SMILE_COLOR[t], lw=1.8,
                    zorder=10, label=label_fmt.format(t=t[:5]))
        else:
            _smile_line(ax, zs, times, Z, t, label_fmt)
    _surface_axes(ax, zs, times, lo, hi)
    # The title and the note go in the LaTeX caption, not in the image: `title` and `footer` are
    # not used.
    if smile_times:
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, fontsize=7.5, loc="upper center", ncol=len(h),
                   bbox_to_anchor=(0.5, SURF_LEGEND_Y), handlelength=1.6, columnspacing=1.4)
    save(fig, out_dir, name, tight=False)
    return f"{name}: {n}/{n_all} cells"


def _representative_days(csv_dir: Path):
    """The date of each representative session (median RV, 90th-percentile RV, stress), from the
    smiles file.
    """
    smiles_path = DATA_DIR / "10_surface_descriptives" / "10_smiles_representative_days_2025.csv"
    sm = pd.read_csv(smiles_path, keep_default_na=False)
    need(sm, ["quote_date", "day_role"], "smiles")
    roles = sm[["day_role", "quote_date"]].drop_duplicates()
    assert set(roles["day_role"]) == set(ROLE_TITLES), set(roles["day_role"])
    return dict(zip(roles["day_role"], roles["quote_date"]))


def _smile_points(csv_dir: Path, day: str):
    """The points of figure A1 for one day: {grid_time: (z, iv)}, z inside Z_RANGE, sorted by z
    (the same points figure_a1 draws).
    """
    path = DATA_DIR / "10_surface_descriptives" / "10_smiles_representative_days_2025.csv"
    sm = pd.read_csv(path, keep_default_na=False)
    need(sm, ["quote_date", "grid_time", "z", "iv"], "smiles")
    sm = sm[sm["quote_date"] == day].copy()
    sm["z"] = pd.to_numeric(sm["z"]); sm["iv"] = pd.to_numeric(sm["iv"])
    out = {}
    for t, g in sm.groupby("grid_time"):
        g = g[(g["z"] >= Z_RANGE[0]) & (g["z"] <= Z_RANGE[1])].sort_values("z")
        out[t] = (g["z"].to_numpy(), g["iv"].to_numpy())
    return out


CELL = 0.25  # mesh drawn every 0.25 in z (as the nodes), every 10 minutes in t


def _points(csv_dir: Path):
    """The strike points of the representative days, with the numeric columns as numbers."""
    p = pd.read_csv(csv_dir / "10_iv_surface_points_repdays_2025.csv", keep_default_na=False,
                    dtype={"quote_date": str, "grid_time": str, "option_type": str})
    need(p, ["quote_date", "grid_time", "option_type", "k", "z", "iv", "iv_atm"], "iv_surface_points_repdays")
    for c in ["k", "z", "iv", "iv_atm"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    return p


def _slices(p_day, times):
    """{minute: (z, iv)}: the usable OTM strikes with z inside Z_RANGE, sorted by z, plus the point
    (0, IV_ATM), which lies on the segment between the nearest put and call (the same interpolation
    that defines IV_ATM, so it does not change the polyline). None if the minute has no IV_ATM or
    no strike on one side.
    """
    out = {}
    for t in times:
        g = p_day[p_day["grid_time"] == t]
        atm = g["iv_atm"].dropna()
        if g.empty or atm.empty:
            out[t] = None
            continue
        g = g[(g["z"] >= Z_RANGE[0]) & (g["z"] <= Z_RANGE[1])].sort_values("z")
        put, call = g[g["z"] < 0], g[g["z"] > 0]
        if put.empty or call.empty:
            out[t] = None
            continue
        z = np.concatenate([put["z"].to_numpy(float), [0.0], call["z"].to_numpy(float)])
        v = np.concatenate([put["iv"].to_numpy(float), [float(atm.iloc[0])], call["iv"].to_numpy(float)])
        assert np.all(np.diff(z) > 0), (t, "z not increasing")
        out[t] = (z, v)
    return out


def _check_lines_on_slices(slices, lines, day):
    """The lines (points of A1) must be exactly the sections of the surface at the smile minutes:
    same strikes, same values.
    """
    for t, (zz, vv) in lines.items():
        sl = slices.get(t)
        assert sl is not None, f"{day} {t}: no section of the surface at the minute of the smile"
        z, v = sl
        keep = z != 0.0
        ok = (keep.sum() == len(zz) and np.allclose(z[keep], zz, rtol=1e-12, atol=0.0)
              and np.allclose(v[keep], vv, rtol=1e-12, atol=0.0))
        assert ok, (f"{day} {t}: the section of the surface does not match the A1 smile "
                    f"({int(keep.sum())} points against {len(zz)})")


def _half(z, v, sign):
    """Half a section, from the ATM point outwards: distances d = sign*z >= 0, increasing."""
    m = sign * z >= 0
    d, w = sign * z[m], v[m]
    o = np.argsort(d, kind="mergesort")
    return d[o], w[o]


def _strip_half(dA, vA, yA, dB, vB, yB, sign):
    """Polygons between two consecutive minutes (yA, yB) on one side. Within the common extent: one
    cell every 0.25 in z, with edges along the two sections through all the strikes of the cell
    (same z on both minutes). Beyond the common extent: the longer section, cell by cell, closed on
    the last point of the other.
    """
    def path(d, w, lo, hi):
        """The points of a section between lo and hi, with the two ends interpolated."""
        dd = np.concatenate([[lo], d[(d > lo) & (d < hi)], [hi]])
        return dd, np.interp(dd, d, w)
    polys, vals = [], []
    DA, DB = float(dA[-1]), float(dB[-1])
    c = min(DA, DB)
    edges = np.arange(0.0, max(DA, DB) + CELL, CELL)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        lo, hi = float(e0), min(float(e1), c)
        if hi <= lo:
            break
        da, va = path(dA, vA, lo, hi)
        db, vb = path(dB, vB, lo, hi)
        polys.append([(sign * x, yA, y) for x, y in zip(da, va)] +
                     [(sign * x, yB, y) for x, y in zip(db[::-1], vb[::-1])])
        vals.append(float(np.mean(np.concatenate([va, vb]))))
    if DA != DB:
        (dW, vW, yW), (dN, vN, yN) = (((dA, vA, yA), (dB, vB, yB)) if DA > DB
                                      else ((dB, vB, yB), (dA, vA, yA)))
        apex = (sign * c, yN, float(np.interp(c, dN, vN)))
        DW = float(dW[-1])
        for e0, e1 in zip(edges[:-1], edges[1:]):
            lo, hi = max(float(e0), c), min(float(e1), DW)
            if hi <= lo:
                continue
            dw, vw = path(dW, vW, lo, hi)
            polys.append([(sign * x, yW, y) for x, y in zip(dw, vw)] + [apex])
            vals.append(float(np.mean(np.append(vw, apex[2]))))
    return polys, vals


def _draw_surface_from_slices(ax, slices, times, norm):
    """Draw the surface from the sections, strip by strip between consecutive minutes and side by
    side. Returns the strips drawn, the strips in all and the number of polygons.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    polys, vals, n_strips = [], [], 0
    for t0, t1 in zip(times[:-1], times[1:]):
        A, B = slices.get(t0), slices.get(t1)
        if A is None or B is None:
            continue
        n_strips += 1
        for sign in (-1.0, 1.0):
            p, w = _strip_half(*_half(*A, sign), _minutes(t0), *_half(*B, sign), _minutes(t1), sign)
            polys += p
            vals += w
    coll = Poly3DCollection(polys, facecolors=[BR_SEQ(norm(x)) for x in vals],
                            edgecolors=(0.25, 0.25, 0.25, 0.3), linewidths=0.2)
    ax.add_collection3d(coll)
    return n_strips, len(times) - 1, len(polys)


def _one_surface_points(slices, times, smile_times, name, out_dir, lines):
    """One 3D surface figure from the strike sections, with the A1 smiles that fall in its time
    window. Returns a note on what was drawn.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers the 3d projection)
    from matplotlib.colors import Normalize
    vals = [sl[1] for sl in slices.values() if sl is not None]
    if not vals:
        return f"{name}: no values, figure not written"
    allv = np.concatenate(vals)
    lo, hi = float(allv.min()), float(allv.max())
    for t in smile_times:
        if t in lines and len(lines[t][1]):
            lo, hi = min(lo, float(np.min(lines[t][1]))), max(hi, float(np.max(lines[t][1])))
    fig = plt.figure(figsize=SURF_FIGSIZE)
    ax = fig.add_axes(SURF_AX_RECT, projection="3d")
    n_strips, n_all, n_poly = _draw_surface_from_slices(
        ax, slices, times, Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1e-9))
    for t in smile_times:
        if t in times and t in lines:
            zz, vv = lines[t]
            ax.plot(zz, np.full(len(zz), _minutes(t)), vv, color=SMILE_COLOR[t], lw=1.8,
                    zorder=10, label=f"smile at {t[:5]}")
    _surface_axes(ax, list(Z_RANGE), times, lo, hi)
    if smile_times:
        h, lab = ax.get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, fontsize=7.5, loc="upper center", ncol=len(h),
                   bbox_to_anchor=(0.5, SURF_LEGEND_Y), handlelength=1.6, columnspacing=1.4)
    save(fig, out_dir, name, tight=False)
    return f"{name}: {n_strips}/{n_all} 10-minute intervals, {n_poly} polygons"


def figure_s2(csv_dir: Path, out_dir: Path):
    """Figure S2: nine 3D surfaces, the three A1 sessions times the three thirds of the day, one
    figure each, each with the A1 smile that falls in its third; from the actual strikes.
    """
    day_of = _representative_days(csv_dir)
    p = _points(csv_dir)
    notes = []
    for role in S_ROLES:
        day = day_of[role]
        pday = p[p["quote_date"] == day]
        lines = _smile_points(csv_dir, day)
        _check_lines_on_slices(_slices(pday, list(lines)), lines, day)
        for wkey, wlab, start, end, smile_t in S_WINDOWS:
            times = _window_grid(start, end)
            notes.append(_one_surface_points(_slices(pday, times), times, [smile_t],
                                             f"17_fig_S2_iv_surface_3d_{day}_{wkey}", out_dir, lines))
    return "; ".join(notes)


def figure_s2d(csv_dir: Path, out_dir: Path):
    """Figure S2D: three 3D surfaces, one per A1 session, over the whole day (38 points), with the
    three A1 smiles; from the actual strikes.
    """
    day_of = _representative_days(csv_dir)
    p = _points(csv_dir)
    notes = []
    for role in S_ROLES:
        day = day_of[role]
        pday = p[p["quote_date"] == day]
        slices = _slices(pday, GRID)
        lines = _smile_points(csv_dir, day)
        _check_lines_on_slices(slices, lines, day)
        notes.append(_one_surface_points(slices, GRID, [t for t, _, _ in SMILE_TIMES],
                                         f"17_fig_S2D_iv_surface_3d_{day}_full_day", out_dir, lines))
    return "lines = sections of the surface at the smile minutes (checked); " + "; ".join(notes)


def figure_s3(csv_dir: Path, out_dir: Path):
    """Figure S3: the median 3D surface across the 247 regular sessions (sample all), with the
    coverage rule of S1: a cell is drawn only if it has a value in at least half of the sessions.
    At the edges the median uses only the days whose quotes reach that node, and should be read as
    such.
    """
    a = pd.read_csv(csv_dir / "10_iv_surface_by_z_agg_2025.csv", keep_default_na=False)
    need(a, ["sample", "grid_time", "z", "n_sessions", "coverage_ok", "iv_median"], "iv_surface_by_z_agg")
    g = a[a["sample"] == "all"].copy()
    g["z"] = pd.to_numeric(g["z"]).round(2)
    ok = g["coverage_ok"].astype(str).str.strip().str.lower() == "true"
    g["iv_shown"] = pd.to_numeric(g["iv_median"], errors="coerce").where(ok)
    zs, Z = _matrix(g, "iv_shown", GRID)
    assert zs[0] == Z_RANGE[0] and zs[-1] == Z_RANGE[1] and Z.shape == (len(zs), 38)
    n_sessions = int(pd.to_numeric(g["n_sessions"]).iloc[0])
    return _one_surface(zs, GRID, Z, [t for t, _, _ in SMILE_TIMES],
                        f"median across the {n_sessions} regular sessions",
                        "17_fig_S3_iv_surface_3d_median", out_dir,
                        label_fmt="median smile at {t}",
                        footer="cells with a value in fewer than half the sessions left empty.")

# R3: implied volatility at the open and realized volatility of the session, 2025.
R3_LOG_SCALE = False  # True: log vertical axis (the gap becomes a constant distance)
# FOMC days and early closes of 2025, and minutes in a calendar year.
FOMC_2025 = list(FOMC_DATES)
EARLY_CLOSES_2025 = set(EARLY_CLOSE_DATES)
MINUTES_PER_YEAR = 525600.0

# Check files for R3 and R4, written by 14_Daily_MZ_robustness.py.
MZ_EX_ANTE_CHECK = DATA_DIR / "14_daily_mz_robustness" / "14_mz_ex_ante_2025.csv"
JENSEN_CHECK = DATA_DIR / "14_daily_mz_robustness" / "14_log_gap_jensen_2025.csv"


def _check_mz_ex_ante(rv: np.ndarray, mfiv: np.ndarray) -> str:
    """The slope in levels of RV_t on MFIV_0931 (full sample) must equal the one in the file of the
    ex ante regressions; if the file is missing the check is skipped. Returns a note.
    """
    if not MZ_EX_ANTE_CHECK.exists():
        print(f"WARNING: {MZ_EX_ANTE_CHECK} is missing: check of the ex ante slope (R3) SKIPPED")
        return f"check against {MZ_EX_ANTE_CHECK.name} SKIPPED: file not found"
    mz = pd.read_csv(MZ_EX_ANTE_CHECK, keep_default_na=False)
    need(mz, ["regressor", "sample", "form", "n", "slope"], "mz_ex_ante")
    row = mz[(mz["regressor"] == "MFIV_0931") & (mz["sample"] == "intero") & (mz["form"] == "levels")]
    assert len(row) == 1, "row MFIV_0931 / intero / levels missing or duplicated"
    row = row.iloc[0]
    assert len(rv) == int(row["n"]), f"{len(rv)} sessions, file {row['n']}"
    b = float(np.polyfit(mfiv, rv, 1)[0])
    assert abs(b - float(row["slope"])) < 1e-6, f"slope {b} against {row['slope']} in the file"
    return f"ex ante slope in levels {b:.4f}, equal to {MZ_EX_ANTE_CHECK.name}"


def figure_r3(csv_dir: Path, out_dir: Path):
    """Figure R3: implied volatility at the open, MFIV_d(09:31), and realized volatility of the
    session, RV_d, day by day in 2025, in per cent: 100 * sqrt(variance / tau_open), with tau_open
    in calendar years. MFIV_d(09:31) is the only ex ante price of the session's variance;
    MFIV_session_t, an average of the session's own quotes, is not.
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import ScalarFormatter
    d = pd.read_csv(csv_dir / "07_daily_regression_panel_2025.csv", keep_default_na=False)
    need(d, ["quote_date", "RV_t", "MFIV_0931", "tau_open", "is_early_close"], "daily panel")
    for c in ["RV_t", "MFIV_0931", "tau_open"]:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    d = d.sort_values("quote_date").reset_index(drop=True)
    assert len(d) == 250 and d["quote_date"].is_unique, f"{len(d)} rows or repeated dates"
    assert d["quote_date"].str[:4].eq("2025").all(), "dates outside 2025"
    v = d[["RV_t", "MFIV_0931", "tau_open"]]
    assert v.notna().all().all(), "missing values in RV_t, MFIV_0931 or tau_open"
    assert (v > 0).all().all(), "non-positive values in RV_t, MFIV_0931 or tau_open"
    # The early closes must be the known ones, and tau_open must be 389 minutes (209 on early
    # closes) in calendar years.
    early = d["is_early_close"].astype(str).str.strip().str.lower().isin(["1", "1.0", "true"])
    assert set(d.loc[early, "quote_date"]) == EARLY_CLOSES_2025, sorted(d.loc[early, "quote_date"])
    minutes = d["tau_open"] * MINUTES_PER_YEAR
    assert np.allclose(minutes[~early], 389.0, rtol=1e-6) and np.allclose(minutes[early], 209.0, rtol=1e-6), \
        "tau_open is not in calendar years or is not 389 (209) minutes"
    note = _check_mz_ex_ante(d["RV_t"].to_numpy(float), d["MFIV_0931"].to_numpy(float))

    # Annualized volatilities in per cent, then the plot with April shaded and the FOMC days
    # marked.
    iv = 100.0 * np.sqrt(d["MFIV_0931"] / d["tau_open"])
    rv = 100.0 * np.sqrt(d["RV_t"] / d["tau_open"])
    x = pd.to_datetime(d["quote_date"])
    april = d["quote_date"].str[5:7] == "04"
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.axvspan(x[april].min() - pd.Timedelta(hours=12), x[april].max() + pd.Timedelta(hours=12),
               color="#9e9e9e", alpha=0.18, lw=0, label=f"April 2025 ({int(april.sum())} sessions)")
    for i, f in enumerate(FOMC_2025):
        ax.axvline(pd.Timestamp(f), color="#6f6f6f", lw=0.6, ls=":", zorder=1,
                   label="FOMC decision day" if i == 0 else None)
    ax.plot(x, iv, color=BLUE, lw=1.1, zorder=3, label=r"implied, opening price $\mathrm{MFIV}_d$(09:31)")
    ax.plot(x, rv, color=RED, lw=0.9, zorder=2, label=r"realized, session $RV_d$")
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    if R3_LOG_SCALE:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
    else:
        ax.set_ylim(0, None)
    ax.set_ylabel("annualized volatility (%)")
    ax.set_xlabel("2025")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, out_dir, "17_fig_R3_implied_vs_realized_vol_2025")
    return (f"{len(d)} sessions, April {int(april.sum())}; medians: implied {np.median(iv):.1f}, "
            f"realized {np.median(rv):.1f}; {note}")


# R4: distribution of the daily log ratio of realized to implied variance.
#
# The two measures of implied variance with their panel titles, and the bin width.
R4_MEASURES = [("MFIV_0931", r"(a) opening price $\mathrm{MFIV}_d$(09:31)"),
               ("MFIV_session_t", r"(b) $\mathrm{MFIV}^{ses}_d$ (calibration)")]
R4_BIN = 0.1


def _check_jensen(d: pd.DataFrame, april: pd.Series) -> str:
    """The statistics of the log ratio must equal those in the Jensen file, for both measures and
    both samples; if the file is missing the check is skipped. Returns a note.
    """
    if not JENSEN_CHECK.exists():
        print(f"WARNING: {JENSEN_CHECK} is missing: check of the log-ratio statistics (R4) SKIPPED")
        return f"check against {JENSEN_CHECK.name} SKIPPED: file not found"
    j = pd.read_csv(JENSEN_CHECK, keep_default_na=False)
    need(j, ["regressor", "sample", "n", "mean_log_ratio", "var_log_ratio", "geometric_ratio",
             "mean_of_ratios", "median_ratio"], "mz_ex_ante_jensen")
    # For each measure and sample: the log ratios, their mean, the geometric ratio, the mean and
    # median of the ratios, and the variance with ddof 0 or 1, whichever the file used.
    ddofs = set()
    for reg, _ in R4_MEASURES:
        for sample, sel in [("intero", np.ones(len(d), bool)), ("senza_aprile", ~april.to_numpy())]:
            row = j[(j["regressor"] == reg) & (j["sample"] == sample)]
            assert len(row) == 1, f"row {reg} / {sample} missing or duplicated"
            row = row.iloc[0]
            ratio = d.loc[sel, "RV_t"].to_numpy(float) / d.loc[sel, reg].to_numpy(float)
            lr = np.log(ratio)
            assert len(lr) == int(row["n"]), f"{reg} {sample}: {len(lr)} sessions, file {row['n']}"
            for name, val in [("mean_log_ratio", lr.mean()), ("geometric_ratio", np.exp(lr.mean())),
                              ("mean_of_ratios", ratio.mean()), ("median_ratio", np.median(ratio))]:
                assert abs(val - float(row[name])) < 1e-9, f"{reg} {sample} {name}: {val} against {row[name]}"
            ok = [k for k in (0, 1) if abs(lr.var(ddof=k) - float(row["var_log_ratio"])) < 1e-9]
            assert ok, f"{reg} {sample} var_log_ratio: {lr.var(ddof=0)} / {lr.var(ddof=1)} against {row['var_log_ratio']}"
            ddofs.update(ok)
    return (f"log-ratio statistics equal to {JENSEN_CHECK.name} "
            f"(variance with ddof {sorted(ddofs)})")


def figure_r4(csv_dir: Path, out_dir: Path):
    """Figure R4: distribution of ln(RV_d / X_d) over the 250 sessions: (a) X_d = MFIV_0931, the ex
    ante gap; (b) X_d = MFIV_session_t, a calibration diagnostic. It is the ex post gap, not the
    variance risk premium.
    """
    d = pd.read_csv(csv_dir / "07_daily_regression_panel_2025.csv", keep_default_na=False)
    cols = ["RV_t"] + [m for m, _ in R4_MEASURES]
    need(d, ["quote_date"] + cols, "daily panel")
    for c in cols:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    d = d.sort_values("quote_date").reset_index(drop=True)
    assert len(d) == 250 and d["quote_date"].is_unique, f"{len(d)} rows or repeated dates"
    assert d["quote_date"].str[:4].eq("2025").all(), "dates outside 2025"
    assert d[cols].notna().all().all(), "missing values"
    assert (d[cols] > 0).all().all(), "non-positive values"
    april = d["quote_date"].str[5:7] == "04"
    note = _check_jensen(d, april)

    # Log ratios, common bins for both panels, and stacked histograms with April on top.
    lrs = {m: np.log(d["RV_t"].to_numpy(float) / d[m].to_numpy(float)) for m, _ in R4_MEASURES}
    allv = np.concatenate(list(lrs.values()))
    lo = np.floor(allv.min() / R4_BIN) * R4_BIN
    hi = np.ceil(allv.max() / R4_BIN) * R4_BIN
    bins = np.arange(lo, hi + R4_BIN / 2, R4_BIN)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    parts = []
    for ax, (m, title) in zip(axes, R4_MEASURES):
        lr = lrs[m]
        ax.hist([lr[~april.to_numpy()], lr[april.to_numpy()]], bins=bins, stacked=True,
                color=[BLUE, RED], edgecolor="white", linewidth=0.3,
                label=[f"other sessions ({int((~april).sum())})", f"April 2025 ({int(april.sum())})"])
        mu = float(lr.mean())
        ax.axvline(mu, color="black", lw=1.1, label="mean log ratio")
        ax.axvline(0.0, color="grey", lw=0.8, ls="--", label="no gap (ratio 1)")
        ax.set_title(f"{title}\ngeometric ratio {np.exp(mu):.3f}", loc="left", fontsize=8)
        ax.set_xlabel(r"$\ln(RV_d / X_d)$")
        ax.set_xlim(lo, hi)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        parts.append(f"{m}: mean {mu:.4f}, sd {lr.std(ddof=1):.3f}")
    axes[0].set_ylabel("sessions")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out_dir, "17_fig_R4_log_gap_distribution_2025")
    return "; ".join(parts) + f"; {note}"


# figure: (function, folder of the main CSV, main CSV).
FIGURES = {
    "A1": (figure_a1, "10_surface_descriptives", "10_smiles_representative_days_2025.csv"),
    "A2": (figure_a2, "10_surface_descriptives", "10_surface_agg_2025.csv"),
    "A3": (figure_a3, "10_surface_descriptives", "10_surface_agg_2025.csv"),
    "B1": (figure_b1, "10_surface_descriptives", "10_gamma_time_profile_2025.csv"),
    "B2": (figure_b2, "10_surface_descriptives", "10_gamma_moneyness_agg_2025.csv"),
    "B3": (figure_b3, "10_surface_descriptives", "10_gamma_moneyness_agg_2025.csv"),
    "C12": (figure_c12, "10_surface_descriptives", "10_liquidity_agg_2025.csv"),
    "B4": (figure_b4, "10_surface_descriptives", "10_vendor_vs_own_agg_2025.csv"),
    "S1": (figure_s1, "10_surface_descriptives", "10_iv_surface_by_z_agg_2025.csv"),
    "S2": (figure_s2, "10_surface_descriptives", "10_iv_surface_points_repdays_2025.csv"),
    "S2D": (figure_s2d, "10_surface_descriptives", "10_iv_surface_points_repdays_2025.csv"),
    "S3": (figure_s3, "10_surface_descriptives", "10_iv_surface_by_z_agg_2025.csv"),
    "R1": (figure_mz, "07_daily_panel", "07_daily_regression_panel_2025.csv"),
    "R2": (figure_effects, "16_intraday_robustness", "16_gamma_effect_size_ci.csv"),
    "daily_gamma": (figure_daily_gamma, "13_daily_regressions", "13_daily_hvol_only_2025.csv"),
    "R3": (figure_r3, "07_daily_panel", "07_daily_regression_panel_2025.csv"),
    "R4": (figure_r4, "07_daily_panel", "07_daily_regression_panel_2025.csv"),
}


def descriptive_figures():
    """Draw every figure in FIGURES, in order; a figure whose CSV is missing is skipped."""
    for key in FIGURES:
        func, folder, fname = FIGURES[key]
        csv_dir = DATA_DIR / folder
        if not (csv_dir / fname).exists():
            print(f"figure {key} skipped: missing {csv_dir / fname}")
            continue
        note = func(csv_dir, OUTPUT_DIR)
        print(f"figure {key} written to {OUTPUT_DIR}" + (f" ({note})" if note else ""))


def main():
    """Draw the figures."""
    descriptive_figures()


if __name__ == "__main__":
    main()
