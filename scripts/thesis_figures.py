"""Regenerate the Chapter 4 review figures that combine both groupings.

Figures written to OUT (default: Data/Running/Review_Figures):
  data_handling_funnel.png      distinct compounds after each cleanup step
  mga_background_fate.png       what the MGA blank threshold removes and keeps
  markers_prepost_fdr.png       Pre/Post compounds at a 5% false discovery rate
  markers_4group_bonferroni.png four-group compounds passing Bonferroni
  prepost_correlation.png       Spearman correlation of each compound with running

Usage:  python thesis_figures.py <project_root> [out_dir]
"""
import contextlib
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "breath_voc"))
import breath_figs as bf          # noqa: E402
import breath_pipeline as bp      # noqa: E402

BLANKS = ("MGA",)                 # the subject inhaled medical-grade air


def run(root, out):
    bf.apply_style()
    os.makedirs(out, exist_ok=True)
    data = os.path.join(root, "Data", "Running", "20260806_Running")
    air = [os.path.join(root, "Data", "Air_Sources", "20260807_Air_sources", "Air_sources_data.csv"),
           os.path.join(root, "Data", "Air_Sources", "20260901_Air_Sources", "Air_Sources_1.csv")]
    res = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for label, mode in (("4-group", "phase_airway"), ("2-group", "phase")):
            cfg = bp.Config(data_dir=data, label=label, group_mode=mode, air_source_paths=tuple(air),
                            background_types=BLANKS)
            cl = bp.clean(cfg)
            res[label] = (cfg, cl, bp.analyse(cfg, cl))
    stages = cleanup_stages(data, air)
    funnel(stages, res, out)
    mga_fate(stages[2], air, res, out)
    markers(res, out)
    correlation(res, out)


def cleanup_stages(data, air):
    raw, _ = bf.load_peak_tables(bf.find_peak_tables(data), verbose=False)
    d1 = bp.merge_dl_isomers(raw, 0.3, verbose=False)
    d2 = d1[~d1["Compound Name"].isin(bp.BLEED_COMPOUNDS)].copy()
    thr, _ = bp.air_blank_threshold(air, BLANKS, 3.0)
    bm = d2.groupby("Compound Name")["Component Area"].mean()
    sh = bm.index.intersection(thr.index)
    drop = set(bm.loc[sh][bm.loc[sh] <= thr.loc[sh]].index)
    return raw, d1, d2, d2[~d2["Compound Name"].isin(drop)]


def funnel(stages, res, out):
    raw, d1, d2, d3 = stages
    d4 = res["2-group"][1]["cleaned_long"]
    st = pd.DataFrame([
        ("Detected by the instrument", raw["Compound Name"].nunique()),
        ("After D/L isomer merging", d1["Compound Name"].nunique()),
        ("After column-bleed removal", d2["Compound Name"].nunique()),
        ("After MGA blank threshold", d3["Compound Name"].nunique()),
        ("After match factor \u2265 70", d4["Compound Name"].nunique()),
        ("After missingness filter, four sample types", len(res["4-group"][2]["compounds"])),
        ("After missingness filter, Pre and Post pooled", len(res["2-group"][2]["compounds"]))],
        columns=["step", "compounds"])
    st.to_csv(os.path.join(out, "data_handling_stages.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    y = np.arange(len(st))[::-1]
    for yi, (s, v) in zip(y, st.values):
        ax.barh(yi, v, color="#D9822B" if "pooled" in s else "#3B6E9E", height=0.62)
        ax.text(v + 25, yi, f"{int(v):,}", va="center", fontsize=bf.SMALL)
    ax.set_yticks(y)
    ax.set_yticklabels(st.step)
    ax.set_xlabel("Distinct compounds remaining")
    ax.set_xlim(0, st.compounds.max() * 1.13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "data_handling_funnel.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def mga_fate(d2, air, res, out):
    mat = bp.air_blank_matrix(air, BLANKS)
    thr = mat.mean(axis=1) + 3 * mat.std(axis=1, ddof=1)
    breath = d2.groupby("Compound Name")["Component Area"].mean()
    tab = pd.DataFrame({"MGA_detected_of_5": mat.gt(0).sum(axis=1), "MGA_mean_area": mat.mean(axis=1),
                        "threshold": thr, "breath_mean_area": breath.reindex(mat.index)})
    tab = tab[tab.MGA_detected_of_5 > 0]
    tab["status"] = np.where(tab.breath_mean_area.isna(), "not in breath",
                             np.where(tab.breath_mean_area <= tab.threshold, "removed as background",
                                      "kept: breath above blank"))
    tab["in4"] = tab.index.isin(res["4-group"][2]["compounds"])
    tab.to_csv(os.path.join(out, "mga_compounds_fate.csv"))
    cnt = tab.status.value_counts()
    rem_c, keep_c, na_c = "#C81E1E", "#2C6FAC", "#BDBDBD"
    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1], hspace=0.32, wspace=0.95)
    ax = fig.add_subplot(gs[0, :])
    left = 0
    for lab, c in (("removed as background", rem_c), ("kept: breath above blank", keep_c), ("not in breath", na_c)):
        v = int(cnt.get(lab, 0))
        ax.barh(0, v, left=left, color=c, height=0.6)
        ax.text(left + v / 2, 0, f"{lab}\n{v}", ha="center", va="center", fontsize=bf.SMALL,
                color="white" if c != na_c else "black")
        left += v
    ax.set_xlim(0, left)
    ax.set_yticks([])
    ax.set_xlabel(f"Compounds detected in at least one of the 5 medical-grade air blanks ({len(tab):,})")
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)

    def panel(a, df, title):
        y = np.arange(len(df))[::-1]
        a.scatter(df.MGA_mean_area.clip(lower=1), y, marker="s", s=26, color="#7A7A7A", zorder=3)
        a.scatter(df.threshold, y, marker="|", s=170, color="black", linewidths=1.6, zorder=4)
        a.scatter(df.breath_mean_area, y, s=40, zorder=5, edgecolors="white", linewidths=0.6,
                  color=[rem_c if s.startswith("removed") else keep_c for s in df.status])
        a.set_yticks(y)
        a.set_yticklabels([(n if len(n) <= 34 else n[:32] + "\u2026") + f"  ({int(r.MGA_detected_of_5)}/5)"
                           for n, r in df.iterrows()], fontsize=bf.TICK)
        a.set_xscale("log")
        a.set_xlabel("Mean peak area (log scale)")
        a.set_title(title, loc="left", fontsize=bf.SMALL)

    panel(fig.add_subplot(gs[1, 0]),
          tab[tab.status == "removed as background"].sort_values("MGA_mean_area", ascending=False).head(20),
          "20 most abundant MGA compounds REMOVED as background")
    kept = tab[tab.status.str.startswith("kept") & tab.in4].sort_values("breath_mean_area", ascending=False)
    panel(fig.add_subplot(gs[1, 1]), kept, f"{len(kept)} MGA compounds KEPT that reach the final analysis")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", color="#7A7A7A", label="MGA mean area"),
                        Line2D([], [], marker="|", ls="", color="black", markersize=12, mew=1.6,
                               label="blank threshold (MGA mean + 3 SD)"),
                        Line2D([], [], marker="o", ls="", color=rem_c, label="breath mean: removed"),
                        Line2D([], [], marker="o", ls="", color=keep_c, label="breath mean: kept")],
               loc="lower center", ncol=4, frameon=False, fontsize=bf.SMALL, bbox_to_anchor=(0.5, -0.01))
    fig.savefig(os.path.join(out, "mga_background_fate.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def markers(res, out):
    for label, col, fn, title in (
            ("2-group", "Significant_FDR_5pct", "markers_prepost_fdr.png",
             "Compounds that differ between Pre and Post (5% false discovery rate)"),
            ("4-group", "Significant_Bonferroni", "markers_4group_bonferroni.png",
             "Compounds that pass Bonferroni correction across the four sample types")):
        r = res[label][2]
        m = r["marker_df"]
        s = m[m[col]].sort_values(["Highest_In_Group", "p_value_BH_FDR"])
        if label == "2-group":
            ann = {x.Compound: f"q = {x.p_value_BH_FDR:.3f}" + (" *" if x.Significant_Bonferroni else "")
                   for x in s.itertuples()}
        else:
            ann = {x.Compound: f"p(Bonf) = {x.p_value_bonferroni:.3f}" for x in s.itertuples()}
        with contextlib.redirect_stdout(io.StringIO()):
            bf.compound_panels(r["normalized"], list(s.Compound), "Group", out, fn, title=title, annotation=ann)


def correlation(res, out):
    r = res["2-group"][2]
    norm = r["normalized"]
    post = norm["Sample Name"].str.startswith("Post").astype(int).values
    mk = r["marker_df"].set_index("Compound")
    rows = [(c, stats.spearmanr(post, norm[c].astype(float).values)[0], bool(mk.loc[c, "Significant_FDR_5pct"]))
            for c in r["compounds"]]
    ct = pd.DataFrame(rows, columns=["compound", "rho", "fdr"]).dropna().sort_values("rho")
    ct.to_csv(os.path.join(out, "prepost_correlation.csv"), index=False)
    cm = bf.group_colors(["Post", "Pre"])
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    y = np.arange(len(ct))
    ax.barh(y, ct.rho, color=[cm["Post"] if v > 0 else cm["Pre"] for v in ct.rho], height=0.68)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([(c if len(c) <= 30 else c[:29] + "\u2026") + (" *" if f else "")
                        for c, f in zip(ct.compound, ct.fdr)])
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman correlation with running")
    ax.text(0.02, 1.01, "higher before", transform=ax.transAxes, color=cm["Pre"], fontsize=bf.SMALL,
            fontweight="bold", va="bottom")
    ax.text(0.98, 1.01, "higher after", transform=ax.transAxes, color=cm["Post"], fontsize=bf.SMALL,
            fontweight="bold", va="bottom", ha="right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "prepost_correlation.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "Data", "Running", "Review_Figures")
    run(root, out)
