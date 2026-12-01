"""
breath_figs.py - shared figure + helper library for the breath-VOC notebooks.

Why this file exists
--------------------
Hospital_Controls, 20260806_Running, 20260806_Running_All_Breath and
Contamination-over-time all ran the same ~2,100-line pipeline with the plotting
code copy-pasted between them. A fix to a figure had to be made four times and
in practice drifted (different figure sizes, different colour cycles, different
titles for the same plot). Every figure now lives here exactly once; the
notebooks keep their data pipeline and call these functions.

Conventions applied to every figure
-----------------------------------
* Three font sizes only, mapped to role (title/axis = base, legend/annotation =
  one step down, ticks = one step further).
* One stable colour per group for the whole session: group "590" is the same
  blue in the PCA, the bar chart and the class overview. The old
  ``plt.cm.tab10(np.linspace(0, 1, n))`` idiom sampled tab10 *continuously*, so
  with n=2 it returned tab10(0.0) and tab10(1.0) - blue and cyan, not tab10's
  own discrete colours - and every group's colour changed whenever the number
  of groups changed.
* No red/green opposition, and one reserved alarm colour for thresholds.
* Point labels are placed by collision search, so replicates that land on top
  of each other (591_U2 / 591_U3) no longer overprint.
* Figures are closed after saving, so a full notebook run doesn't accumulate
  19 open figures.

Everything here depends only on numpy / pandas / matplotlib / scipy.
"""

from __future__ import annotations

import os
import re
import itertools

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats

__all__ = [
    "apply_style", "project_root", "resolve_data_dir", "output_dir",
    "group_colors", "save", "background_compound_set",
    "find_peak_tables", "load_peak_tables", "parse_running_name", "sample_census",
    "classification_validation",
    "chromatogram", "compound_panels", "f_ratio_analysis", "pca_variance",
    "pca_scores", "pca_biplot", "kmeans_elbow", "kmeans_clustering",
    "centroid_distance", "lda_decision_boundary", "lda_probabilities",
    "marker_lollipop", "top_marker_per_group", "compound_by_group",
    "all_compounds_by_group", "compound_class_by_group", "voc_load_with_stats",
    "classify_compound", "shorten",
]

# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------

BASE, SMALL, TICK = 11, 9, 8          # the only three font sizes used
ALARM = "#C81E1E"                     # thresholds / significance lines only
NEUTRAL = "#4D4D4D"                   # stems, reference lines, annotation text
RAW_PEAK = "#5B8FB9"                  # raw chromatogram
CLEAN_PEAK = "#2E7D5B"                # cleaned chromatogram

# tab10 without red (reserved for ALARM) and without grey
_GROUP_CYCLE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b",
    "#e377c2", "#17becf", "#bcbd22", "#636EFA", "#B6992D",
]

_COLOR_REGISTRY: dict[str, str] = {}


def apply_style(base: int = BASE, small: int = SMALL, tick: int = TICK) -> None:
    """Set the rcParams every figure in this library assumes.

    Call once per notebook, after the imports.
    """
    global BASE, SMALL, TICK
    BASE, SMALL, TICK = base, small, tick
    mpl.rcParams.update({
        "figure.dpi": 150,            # on-screen; savefig uses 300
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": base,
        "axes.titlesize": base,
        "axes.labelsize": base,
        "axes.titleweight": "normal",  # sentence titles, not shouted
        "axes.labelweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 20.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.fontsize": small,
        "legend.frameon": False,
        "legend.title_fontsize": small,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.6,
        "errorbar.capsize": 3,
    })


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

def project_root(start: str | None = None, marker: str = "Data") -> str:
    """Walk up from *start* until a directory containing *marker* is found.

    The three main notebooks were written when they lived in ``Code/`` and
    hard-coded ``../Data/``; after the move into ``Code/Analysis Library/``
    that path resolves to ``Code/Data``, which does not exist, so the
    notebooks could not load anything. Resolving the root by search makes the
    notebooks insensitive to how deep they sit.
    """
    here = os.path.abspath(start or os.getcwd())
    for _ in range(6):
        if os.path.isdir(os.path.join(here, marker)):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    raise FileNotFoundError(
        f"No directory containing {marker!r} found above {start or os.getcwd()!r}"
    )


def resolve_data_dir(*parts: str, start: str | None = None) -> str:
    """Absolute path to ``<project root>/Data/<parts...>``."""
    path = os.path.join(project_root(start), "Data", *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def output_dir(data_dir: str, env_var: str = "BREATH_OUTPUT_DIR") -> str:
    """``<data_dir>/Outputs``, or the override in *env_var* if set.

    The override exists so the pipeline can be re-run against a scratch
    directory without touching the archived figures.
    """
    override = os.environ.get(env_var)
    out = override if override else os.path.join(data_dir, "Outputs")
    os.makedirs(out, exist_ok=True)
    return out


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------

def group_colors(groups) -> dict:
    """Stable {group: colour}. A group keeps its colour for the whole session.

    Registering globally means the blanks group appearing in one figure cannot
    shift the colours of the patient groups in the next one.
    """
    for g in sorted(map(str, groups)):
        if g not in _COLOR_REGISTRY:
            _COLOR_REGISTRY[g] = _GROUP_CYCLE[len(_COLOR_REGISTRY) % len(_GROUP_CYCLE)]
    return {g: _COLOR_REGISTRY[str(g)] for g in groups}


def _cluster_colors(k: int) -> list:
    """Colours for k-means cluster ids - deliberately a different family from
    the group palette, since clusters and true groups are different things and
    appear side by side in the same figure."""
    return [plt.get_cmap("Dark2").colors[i % 8] for i in range(k)]


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------

def shorten(name: str, width: int = 34) -> str:
    """Trim a NIST library name for use as a tick label, keeping the head."""
    name = str(name)
    return name if len(name) <= width else name[: width - 1].rstrip(" ,-") + "\u2026"


def save(fig, outdir: str, filename: str, verbose: bool = True) -> str:
    """Save at 300 dpi and close. Returns the path written."""
    path = os.path.join(outdir, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"  saved: {filename}")
    return path


def _label_points(ax, xs, ys, labels, fontsize=None, pad=3.0, max_labels=None):
    """Annotate points, searching offsets so labels don't overprint.

    Tries eight positions around each point in order of preference and keeps
    the first whose text box misses every already-placed box and every marker.
    Replicates that coincide in score space therefore fan out instead of
    stacking into an unreadable blob.
    """
    fontsize = fontsize or SMALL
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    offsets = [(6, 6), (6, -10), (-6, 6), (-6, -10),
               (10, 0), (-10, 0), (0, 10), (0, -12)]
    # existing TWSS boxes and the legend are obstacles too
    placed = [t.get_window_extent(renderer) for t in ax.texts if t.get_text().startswith("TWSS")]
    if ax.get_legend() is not None:
        placed.append(ax.get_legend().get_window_extent(renderer))
    # marker positions in display space, to be avoided
    pts = ax.transData.transform(np.column_stack([xs, ys]))

    # When many points coincide no offset search can separate their labels:
    # 13 samples inside one marker radius produce 13 overprinted strings. Label
    # the most isolated points instead (nearest-neighbour distance in display
    # space) and leave the dense core unlabelled - the figure says where the
    # samples are, the table says which is which.
    order = range(len(pts))
    if max_labels is not None and len(pts) > max_labels:
        from scipy.spatial.distance import cdist
        d = cdist(pts, pts)
        np.fill_diagonal(d, np.inf)
        isolation = d.min(axis=1)
        order = list(np.argsort(isolation)[::-1][:max_labels])
        xs = np.asarray(xs)[order]
        ys = np.asarray(ys)[order]
        labels = np.asarray(labels)[order]

    for (x, y, lab) in zip(xs, ys, labels):
        best, best_overlap = None, None
        for dx, dy in offsets:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            t = ax.annotate(str(lab), (x, y), xytext=(dx, dy),
                            textcoords="offset points", fontsize=fontsize,
                            ha=ha, va=va, color=NEUTRAL, zorder=6)
            bb = t.get_window_extent(renderer).expanded(1.0 + pad / 100, 1.0 + pad / 100)
            n_over = sum(bb.overlaps(p) for p in placed)
            n_over += sum(bb.contains(px, py) for px, py in pts)
            if n_over == 0:
                if best is not None:
                    best.remove()      # drop the earlier, overlapping candidate
                best, best_overlap = t, 0
                break
            if best_overlap is None or n_over < best_overlap:
                if best is not None:
                    best.remove()
                best, best_overlap = t, n_over
            else:
                t.remove()
        if best is not None:
            placed.append(best.get_window_extent(renderer))
    return placed


def _confidence_ellipse(ax, x, y, color, n_std=2.0, **kw):
    """Covariance (not axis-aligned) ellipse; skipped below 3 points.

    The previous code drew width=4*std_x, height=4*std_y from the per-axis
    standard deviations, which is an axis-aligned box-ellipse that ignores the
    correlation between the two axes, and it drew it for clusters of 2.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)) or np.linalg.det(cov) <= 0:
        return None
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    e = Ellipse((x.mean(), y.mean()), width=w, height=h, angle=angle,
                facecolor="none", edgecolor=color, linestyle=(0, (4, 3)),
                linewidth=1.2, alpha=0.8, zorder=1, **kw)
    ax.add_patch(e)
    return e


def _bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values (same ordering as the input)."""
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adj = np.empty(n)
    adj[order] = ranked
    out[ok] = adj
    return out


def _min_attainable_p(n_in: int, n_out: int) -> float:
    """Smallest p a one-sided Mann-Whitney U can return for these group sizes.

    With 3 in-group vs 6 out-of-group replicates the floor is 1/C(9,3) = 0.0119,
    i.e. -log10(p) can never exceed 1.93 no matter how clean the separation.
    Several compounds landing on exactly that floor is a sample-size artefact,
    not a tie in the evidence, so every p-value figure in this library draws
    the floor explicitly.
    """
    if n_in < 1 or n_out < 1:
        return np.nan
    from math import comb
    return 1.0 / comb(n_in + n_out, n_in)


def background_compound_set(paths, types=("A", "MGA"), verbose=True):
    """Union of compound names seen in the named air-source sample types.

    *paths* may be a single CSV path or several: pooling the 20260807 and
    20260901 air-source batches gives a background list supported by more
    than one sampling day, and the 20260901 batch is the only one containing
    MGA1. ZAG (zero-air generator) is excluded by default, as before.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    compounds, per_file = set(), {}
    for p in paths:
        air = pd.read_csv(p, encoding="latin-1")
        air["Air_Sample_Type"] = air["File Name"].str.extract(
            r"^([A-Za-z]+)\d*\.D$", expand=False)
        keep = air[air["Air_Sample_Type"].isin(list(types))]
        names = set(keep["Compound Name"].dropna().unique())
        per_file[os.path.basename(p)] = (names, sorted(air["Air_Sample_Type"].dropna().unique()))
        compounds |= names
    if verbose:
        for fname, (names, seen) in per_file.items():
            print(f"  {fname}: sample types {seen} -> {len(names)} background compounds")
        if len(per_file) > 1:
            print(f"  union over {len(per_file)} batches: {len(compounds)} background compounds")
    return compounds


# --------------------------------------------------------------------------
# ingestion
# --------------------------------------------------------------------------

def find_peak_tables(folder, recursive=True):
    """Every picked-peak CSV under *folder*, excluding any Outputs/ directory."""
    pattern = os.path.join(folder, "**", "*.csv") if recursive else os.path.join(folder, "*.csv")
    return sorted(
        f for f in glob_csv(pattern, recursive)
        if os.sep + "Outputs" + os.sep not in f
    )


def glob_csv(pattern, recursive):
    import glob as _glob
    return _glob.glob(pattern, recursive=recursive)


def load_peak_tables(paths, verbose=True):
    """Concatenate picked-peak exports, keeping every physical sample distinct.

    The Running batch is split over two exports and the replicate numbering
    restarts in each, so ``PostL2`` exists in both files while referring to two
    different TD tubes. Concatenating without intervention sends both into the
    long-to-wide pivot under one name, where ``aggfunc='first'`` keeps one and
    silently discards the other - three of the 22 Running samples were being
    lost this way.

    Labels that occur in only one file keep their original name. A label found
    in several files is suffixed ``-1``, ``-2``, ... in file-modification order
    (oldest first), and the mapping is printed and returned so the suffix can
    be traced back to an acquisition.

    Returns (long_df, provenance_df).
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = sorted(paths, key=os.path.getmtime)

    raw = {}
    for p in paths:
        d = pd.read_csv(p, encoding="latin-1", low_memory=False)
        d["Source_File"] = os.path.basename(p)
        d["Base_Name"] = d["File Name"].astype(str).str.replace(r"\.D$", "", regex=True)
        raw[p] = d

    # which base labels appear in more than one file?
    seen = {}
    for p, d in raw.items():
        for lab in d["Base_Name"].unique():
            seen.setdefault(lab, []).append(p)
    collisions = {lab: ps for lab, ps in seen.items() if len(ps) > 1}

    prov = []
    for p, d in raw.items():
        suffix_index = {lab: ps.index(p) + 1 for lab, ps in collisions.items() if p in ps}
        d["Sample Name"] = [
            f"{lab}-{suffix_index[lab]}" if lab in suffix_index else lab
            for lab in d["Base_Name"]
        ]
        for lab, grp in d.groupby("Sample Name"):
            prov.append({
                "Sample Name": lab,
                "Base_Name": grp["Base_Name"].iloc[0],
                "Source_File": os.path.basename(p),
                "Acquired_File_mtime": pd.Timestamp(os.path.getmtime(p), unit="s"),
                "n_peaks": len(grp),
            })

    long_df = pd.concat(raw.values(), ignore_index=True)
    prov_df = pd.DataFrame(prov).sort_values("Sample Name").reset_index(drop=True)

    if verbose:
        print(f"  loaded {len(paths)} peak table(s): {long_df.shape[0]:,} rows, "
              f"{long_df['Sample Name'].nunique()} distinct samples")
        if collisions:
            print(f"  {len(collisions)} label(s) present in more than one export, "
                  f"renamed so both physical samples survive the pivot:")
            for lab, ps in sorted(collisions.items()):
                for i, p in enumerate(ps, 1):
                    print(f"    {lab} -> {lab}-{i}  ({os.path.basename(p)})")
    return long_df, prov_df


def parse_running_name(name):
    """'PreU2' / 'PostL1-2' -> (Phase, Airway, Replicate).

    Phase is Pre/Post (before/after the run), Airway is U/L (upper/lower).
    The trailing number is a collection index, not a subject: the Running
    study is a single-patient case study.
    """
    m = re.match(r"^(Pre|Post)(U|L)(\d+)(?:-(\d+))?$", str(name), re.IGNORECASE)
    if not m:
        return None, None, None
    return m.group(1).capitalize(), m.group(2).upper(), int(m.group(3))


def sample_census(long_df, outdir, filename="running_sample_census.png",
                  title="Breath collections per sample type"):
    """Census of collections per sample type, each dot one TD tube.

    Shows provenance as well as count, since the batch is split over two
    exports and the split is the reason three samples used to go missing.
    """
    s = (long_df.drop_duplicates("Sample Name")
         [["Sample Name", "Source_File"]].reset_index(drop=True))
    parsed = s["Sample Name"].apply(parse_running_name)
    s["Phase"] = [p[0] for p in parsed]
    s["Airway"] = [p[1] for p in parsed]
    s["Type"] = s["Phase"] + "_" + s["Airway"]

    order = ["Pre_U", "Pre_L", "Post_U", "Post_L"]
    order = [t for t in order if t in set(s["Type"])] + \
            sorted(set(s["Type"].dropna()) - set(order))
    files = sorted(s["Source_File"].unique())
    fcolor = {f: _GROUP_CYCLE[i] for i, f in enumerate(files)}

    counts = (s.groupby(["Type", "Source_File"]).size().unstack(fill_value=0)
              .reindex(order).fillna(0))

    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    ypos = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for f in files:
        vals = counts[f].values if f in counts else np.zeros(len(order))
        ax.barh(ypos, vals, left=left, height=0.62, color=fcolor[f],
                edgecolor="white", linewidth=0.8, label=f, zorder=3)
        left += vals

    for y, t in zip(ypos, order):
        ax.annotate(f"{int(counts.loc[t].sum())}", (counts.loc[t].sum(), y),
                    xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=SMALL, color=NEUTRAL)

    ax.set_yticks(ypos)
    ax.set_yticklabels([t.replace("_U", " \u00b7 upper airway").replace("_L", " \u00b7 lower airway")
                        for t in order])
    ax.set_xlabel("Breath collections (one per thermal-desorption tube)")
    ax.set_title(title, loc="left")
    ax.set_xlim(0, left.max() * 1.14)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.legend(title="Source export", loc="lower right")
    fig.text(0.0, -0.06,
             "Single-patient case study; the number in each label is a collection index, not a subject.",
             fontsize=SMALL, color=NEUTRAL)
    save(fig, outdir, filename)
    return s


# ==========================================================================
# FIGURES
# ==========================================================================

def chromatogram(rt, area, outdir, filename, stage, n_compounds, n_peaks,
                 color=RAW_PEAK, ymax=None, n_annotate=5, names=None):
    """Reconstructed chromatogram from the picked-peak list.

    Revisions over the inline version: the before/after pair can be locked to a
    common y-limit (pass the returned ``ymax`` into the second call) so the
    cleanup is readable as a change in peak *population* rather than a change
    in axis scale; the tallest retained peaks are named; and the title states
    the stage plainly with counts in the subtitle rather than one long string.
    """
    rt = np.asarray(rt, float)
    area = np.asarray(area, float)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.vlines(rt, 0, area, linewidth=0.7, color=color, alpha=0.85)
    ax.set_xlabel("Retention time (min)")
    ax.set_ylabel("Component area")
    fig.canvas.draw()
    _off = ax.yaxis.get_major_formatter().get_offset()
    if _off:
        ax.yaxis.get_offset_text().set_visible(False)
        ax.set_ylabel(f"{ax.get_ylabel()} ({_off})")
    ax.set_title(stage, loc="left")
    ax.text(0.0, 1.005,
            f"{n_compounds:,} unique compounds, {n_peaks:,} peak detections; "
            f"tallest peak {area.max():.3g}",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")

    if names is not None and n_annotate:
        top = np.argsort(area)[::-1][:n_annotate]
        _label_points(ax, rt[top], area[top],
                      [shorten(names[i], 22) for i in top], fontsize=TICK)

    top_limit = ymax if ymax is not None else (area.max() * 1.12 if area.size else 1)
    ax.set_ylim(0, top_limit)
    ax.set_xlim(left=max(0, rt.min() - 0.5) if rt.size else 0)
    ax.margins(x=0.02)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    save(fig, outdir, filename)
    return top_limit


def compound_panels(df_normalized, compounds, group_col, outdir, filename,
                    title, annotation=None, ncols=5, value_fmt="{:.3f}"):
    """Small multiples, one panel per compound: bar = group mean, error bar = SD,
    open circles = individual collections.

    This restores the bar-with-error-bar form of the original notebook
    (top_10_vocs_by_abundance, top_20_vocs_individual_plots), with two changes:
    the error bar is the standard deviation rather than the standard error,
    because the spread between collections is the quantity of interest, and
    every collection is overplotted so a bar never hides how few points it
    summarises. Panels are laid out in a grid rather than one tall strip.

    *annotation* maps compound -> short string (e.g. the F-ratio) shown under
    the panel title.
    """
    compounds = list(compounds)
    groups = sorted(df_normalized[group_col].astype(str).unique(),
                    key=lambda g: (0 if g.startswith("Pre") else 1, g))
    cmap = group_colors(groups)
    n = len(compounds)
    ncols = min(ncols, max(1, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.7 * nrows),
                             squeeze=False)
    rng = np.random.default_rng(0)

    for idx, compound in enumerate(compounds):
        ax = axes[idx // ncols][idx % ncols]
        for gi, g in enumerate(groups):
            vals = df_normalized.loc[
                df_normalized[group_col].astype(str) == g, compound].astype(float).values
            if vals.size == 0:
                ax.text(gi, 0, "n.d.", ha="center", va="bottom",
                        fontsize=TICK, color=NEUTRAL)
                continue
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            ax.bar(gi, mean, width=0.64, color=cmap[g], edgecolor="black",
                   linewidth=0.7, zorder=2)
            if sd > 0:
                ax.errorbar(gi, mean, yerr=sd, fmt="none", ecolor="black",
                            elinewidth=1.1, capsize=4, capthick=1.1, zorder=5)
            jitter = rng.uniform(-0.15, 0.15, vals.size) if vals.size > 1 else np.zeros(1)
            ax.scatter(gi + jitter, vals, s=13, facecolors="white", edgecolors=NEUTRAL,
                       linewidths=0.7, zorder=6)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=30 if max(map(len, groups)) > 5 else 0,
                           ha="right" if max(map(len, groups)) > 5 else "center",
                           fontsize=TICK)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="y", labelsize=TICK)
        head = shorten(compound, 26)
        sub = f"\n{annotation[compound]}" if annotation and compound in annotation else ""
        ax.set_title(f"{idx + 1}. {head}{sub}", fontsize=SMALL, loc="left")
        if idx % ncols == 0:
            ax.set_ylabel("TIC-normalised\nabundance", fontsize=SMALL)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    fig.suptitle(title, x=0.01, ha="left", fontsize=BASE)
    fig.text(0.01, -0.01,
             "Bars: group mean. Error bars: standard deviation. Circles: individual "
             "breath collections (one thermal-desorption tube each).",
             fontsize=SMALL, color=NEUTRAL)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, outdir, filename)



def f_ratio_analysis(f_df, n_features, outdir, filename="f_ratio_analysis.png",
                     n_show=20, f_ci=None):
    """Ranked F-ratios + the distribution they were cut from.

    Revisions: significance is shown by a marker and a single alarm-coloured
    reference line rather than by recolouring bars red vs blue (red/green and
    red/blue category pairs both fail CVD guidance and the colour was doing the
    same job as the axis); bars become lollipops so the long NIST names have
    room; and the selection cutoff is stated once.
    """
    top = f_df.head(n_show).iloc[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6),
                                   gridspec_kw={"width_ratios": [1.45, 1]})

    ypos = np.arange(len(top))
    ax1.hlines(ypos, (0.5 * top["F-ratio"].min()) if f_ci is not None else 0, top["F-ratio"],
               color=NEUTRAL, linewidth=1.0, alpha=0.6)
    if f_ci is not None:
        lo = np.array([f_ci.get(c, (np.nan, np.nan))[0] for c in top["Compound"]])
        hi = np.array([f_ci.get(c, (np.nan, np.nan))[1] for c in top["Compound"]])
        fv = top["F-ratio"].to_numpy(float)
        ax1.errorbar(fv, ypos, xerr=[np.clip(fv - lo, 0, None), np.clip(hi - fv, 0, None)],
                     fmt="none", ecolor=NEUTRAL, elinewidth=0.9, capsize=2, zorder=2)
        ax1.text(0.0, 1.005, "error bars: bootstrap 95% CI (resampling collections within group); log axis",
                 transform=ax1.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
        ax1.set_xscale("log")
    sig = top["p-value"] < 0.05
    ax1.scatter(top["F-ratio"][sig], ypos[sig.values], s=34, color=_GROUP_CYCLE[0],
                zorder=3, label="p < 0.05 (uncorrected)")
    ax1.scatter(top["F-ratio"][~sig], ypos[~sig.values], s=34, facecolors="white",
                edgecolors=NEUTRAL, linewidths=1.0, zorder=3, label="p \u2265 0.05")
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([shorten(c, 32) for c in top["Compound"]])
    ax1.set_xlabel("F-ratio (one-way ANOVA across groups)")
    ax1.set_title(f"Top {len(top)} compounds by F-ratio", loc="left", pad=14 if f_ci is not None else 6)
    ax1.set_ylim(-0.8, len(top) - 0.2)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)

    ax2.hist(f_df["F-ratio"].dropna(), bins=40, color=_GROUP_CYCLE[0], alpha=0.75)
    cutoff = f_df["F-ratio"].iloc[n_features - 1]
    ax2.axvline(cutoff, color=ALARM, linestyle="--", linewidth=1.5)
    ax2.annotate(f"top-{n_features} cutoff\nF = {cutoff:.2f}",
                 xy=(cutoff, ax2.get_ylim()[1] * 0.92), xytext=(6, 0),
                 textcoords="offset points", fontsize=SMALL, color=ALARM,
                 va="top", ha="left")
    ax2.set_xlabel("F-ratio")
    ax2.set_ylabel("Compounds")
    ax2.set_title(f"Distribution across all {len(f_df)} compounds", loc="left")

    fig.tight_layout()
    save(fig, outdir, filename)


def pca_variance(explained_ratio, n_components_80, outdir,
                 filename="pca_variance_explained.png", ev_ci=None):
    """Scree + cumulative variance, with the 80% rule marked once."""
    ev = np.asarray(explained_ratio, float) * 100
    cum = np.cumsum(ev)
    k = np.arange(1, len(ev) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax1.plot(k, cum, "o-", color=_GROUP_CYCLE[0], markersize=5)
    ax1.axhline(80, color=NEUTRAL, linestyle=":", linewidth=1.2)
    ax1.axvline(n_components_80, color=ALARM, linestyle="--", linewidth=1.4)
    ax1.annotate(f"{n_components_80} components reach 80%",
                 xy=(n_components_80, cum[n_components_80 - 1]),
                 xytext=(8, -14), textcoords="offset points",
                 fontsize=SMALL, color=ALARM)
    ax1.set_xlabel("Components retained")
    ax1.set_ylabel("Cumulative variance (%)")
    ax1.set_title("Cumulative variance explained", loc="left")
    ax1.set_xticks(k)
    ax1.set_ylim(0, 104)

    ax2.plot(k, ev, "o-", color=_GROUP_CYCLE[1], markersize=5)
    if ev_ci is not None:
        lo, hi = np.asarray(ev_ci[0], float)[:len(ev)], np.asarray(ev_ci[1], float)[:len(ev)]
        ax2.errorbar(k, ev, yerr=[np.clip(ev - lo, 0, None), np.clip(hi - ev, 0, None)],
                     fmt="none", ecolor=NEUTRAL, elinewidth=1.0, capsize=3)
        ax2.text(0.98, 0.97, "error bars: bootstrap 95% CI", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=SMALL, color=NEUTRAL)
    ax2.set_xlabel("Component")
    ax2.set_ylabel("Variance (%)")
    ax2.set_title("Scree plot", loc="left")
    ax2.set_xticks(k)
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    save(fig, outdir, filename)


def group_twss(scores_df, xpc="PC1", ypc="PC2", group_col="Sample_Type"):
    """Per-group TWSS as defined by Frobenius et al. (2026), Eq. 3.

    For each known group k the centroid c_k is the mean of the group's scores in
    the (xpc, ypc) plane. TWSS_k is the sum over the group's samples of the
    squared Euclidean distance |q_j - c_k|^2, and the mean TWSS is TWSS_k / n_k,
    which Frobenius et al. print beside each centroid (smaller = tighter group,
    more chemically similar samples). The SD of the per-sample squared
    distances is returned so the mean TWSS can carry an error bar.
    """
    rows = []
    for g, sub in scores_df.groupby(scores_df[group_col].astype(str)):
        q = sub[[xpc, ypc]].to_numpy(float)
        c = q.mean(axis=0)
        d2 = ((q - c) ** 2).sum(axis=1)
        rows.append({"Group": g, "n": len(q), f"centroid_{xpc}": c[0], f"centroid_{ypc}": c[1],
                     f"sd_{xpc}": q[:, 0].std(ddof=1) if len(q) > 1 else 0.0,
                     f"sd_{ypc}": q[:, 1].std(ddof=1) if len(q) > 1 else 0.0,
                     "TWSS": d2.sum(), "mean_TWSS": d2.mean(),
                     "sd_sq_distance": d2.std(ddof=1) if len(q) > 1 else 0.0,
                     "sq_distances": d2})
    return pd.DataFrame(rows)


def _draw_centroids(ax, tw, xpc, ypc, cmap, annotate=True, min_sep=0.14):
    """Centroid marker with +/- 1 SD crosshair error bars and the mean TWSS.

    The TWSS label is printed beside a centroid only when no other centroid
    lies within *min_sep* of the axis span (otherwise the labels would print on
    top of each other); the value is always in the legend as well.
    """
    cx_all = tw[f"centroid_{xpc}"].to_numpy(float); cy_all = tw[f"centroid_{ypc}"].to_numpy(float)
    xs = np.ptp(np.r_[cx_all, ax.get_xlim()]) or 1.0; ys = np.ptp(np.r_[cy_all, ax.get_ylim()]) or 1.0
    for i, (_, r) in enumerate(tw.iterrows()):
        cx, cy = r[f"centroid_{xpc}"], r[f"centroid_{ypc}"]
        ax.errorbar(cx, cy, xerr=r[f"sd_{xpc}"], yerr=r[f"sd_{ypc}"], fmt="none",
                    ecolor=cmap[r["Group"]], elinewidth=1.3, capsize=4, capthick=1.3,
                    alpha=0.9, zorder=4)
        ax.scatter([cx], [cy], marker="D", s=70, color=cmap[r["Group"]],
                   edgecolors="black", linewidths=1.0, zorder=5)
        d = np.hypot((cx_all - cx) / xs, (cy_all - cy) / ys); d[i] = np.inf
        if annotate and d.min() > min_sep:
            ax.annotate(f"TWSS {r['mean_TWSS']:.2f}", (cx, cy), xytext=(9, -13),
                        textcoords="offset points", fontsize=SMALL, color="black",
                        zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                            ec=cmap[r["Group"]], lw=0.8, alpha=0.9))


def pca_scores(pca_df, explained_ratio, outdir, filename, xpc="PC1", ypc="PC2",
               title=None, group_col="Sample_Type", label_col="Sample_Name",
               ellipses=True, twss=True):
    """PCA score plot with group centroids, SD error bars and Frobenius mean TWSS.

    Each sample type gets a centroid (diamond) with +/- 1 SD crosshair error bars
    along both axes, and its mean TWSS (Frobenius et al. 2026, Eq. 3: mean
    squared distance of the group's samples to its centroid in this plane) is
    printed beside the centroid and in the legend. Labels are placed by
    collision search; covariance ellipses are drawn only for groups of >= 3.
    Returns the per-group TWSS table.
    """
    ev = np.asarray(explained_ratio, float) * 100
    xi, yi = int(xpc[2:]) - 1, int(ypc[2:]) - 1
    groups = sorted(pca_df[group_col].astype(str).unique())
    cmap = group_colors(groups)
    tw = group_twss(pca_df, xpc, ypc, group_col)
    twd = tw.set_index("Group")["mean_TWSS"].to_dict()

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for g in groups:
        m = pca_df[group_col].astype(str) == g
        n = int(m.sum())
        lab = f"{g} (n={n}), mean TWSS {twd[g]:.2f}" if twss else f"{g} (n={n})"
        ax.scatter(pca_df.loc[m, xpc], pca_df.loc[m, ypc], s=80, alpha=0.85,
                   color=cmap[g], edgecolors="white", linewidths=1.0,
                   label=lab, zorder=3)
        if ellipses:
            _confidence_ellipse(ax, pca_df.loc[m, xpc], pca_df.loc[m, ypc], cmap[g])
    if twss:
        _draw_centroids(ax, tw, xpc, ypc, cmap)

    ax.axhline(0, color=NEUTRAL, linewidth=0.7, alpha=0.4, zorder=0)
    ax.axvline(0, color=NEUTRAL, linewidth=0.7, alpha=0.4, zorder=0)
    ax.set_xlabel(f"{xpc} ({ev[xi]:.1f}% variance)")
    ax.set_ylabel(f"{ypc} ({ev[yi]:.1f}% variance)")
    ax.set_title(title or f"{xpc} vs {ypc} scores", loc="left")
    if twss:
        ax.text(0.0, 1.005, "diamonds: group centroids, error bars 1 SD; "
                "TWSS: mean squared distance to centroid (Frobenius et al. 2026)",
                transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.margins(0.16)
    ax.legend(loc="best", fontsize=SMALL)
    if label_col in pca_df.columns:
        _label_points(ax, pca_df[xpc].values, pca_df[ypc].values,
                      pca_df[label_col].values, fontsize=TICK, max_labels=10)
    save(fig, outdir, filename)
    return tw


def pca_biplot(pca_df, explained_ratio, loadings, compounds, outdir,
               filename="pca_biplot.png", group_col="Sample_Type",
               n_arrows=8, title="Scores and compound loadings"):
    """Biplot with loadings scaled to the score range.

    Revisions: the arrow scale is derived from the score extent instead of a
    hard-coded ``scale_factor = 3`` (which sent arrows off-axis or left them
    invisible depending on the dataset); loading labels drop the yellow
    highlight boxes, which failed contrast against the arrows; and only the
    *n_arrows* longest loadings are drawn, since 20 overlapping arrows from the
    origin cannot be read.
    """
    ev = np.asarray(explained_ratio, float) * 100
    groups = sorted(pca_df[group_col].astype(str).unique())
    cmap = group_colors(groups)

    L = loadings.loc[list(compounds), ["PC1", "PC2"]].copy()
    L["len"] = np.hypot(L["PC1"], L["PC2"])
    L = L.sort_values("len", ascending=False).head(n_arrows)

    span = max(pca_df["PC1"].abs().max(), pca_df["PC2"].abs().max())
    scale = 0.8 * span / max(L["len"].max(), 1e-12)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for g in groups:
        m = pca_df[group_col].astype(str) == g
        ax.scatter(pca_df.loc[m, "PC1"], pca_df.loc[m, "PC2"], s=80, alpha=0.9,
                   color=cmap[g], edgecolors="white", linewidths=1.0,
                   label=f"{g} (n={int(m.sum())})", zorder=3)

    for compound, row in L.iterrows():
        dx, dy = row["PC1"] * scale, row["PC2"] * scale
        ax.annotate("", xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=NEUTRAL,
                                    linewidth=1.1, alpha=0.85))
        ax.text(dx * 1.06, dy * 1.06, shorten(compound, 18), fontsize=TICK,
                color=NEUTRAL, ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top")

    ax.axhline(0, color=NEUTRAL, linewidth=0.7, alpha=0.4, zorder=0)
    ax.axvline(0, color=NEUTRAL, linewidth=0.7, alpha=0.4, zorder=0)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.set_title(title, loc="left")
    ax.text(0.0, 1.005, f"arrows: {len(L)} largest loadings, scaled to the score range",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.margins(0.2)
    ax.legend(loc="best")
    save(fig, outdir, filename)


def kmeans_elbow(k_values, twss, optimal_k, outdir,
                 filename="kmeans_elbow_plot.png", silhouette=None, twss_sd=None):
    """TWSS vs k with every value printed and the detected elbow; silhouette in a panel below."""
    k_values = list(k_values)
    if silhouette is not None:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.2), sharex=True,
                                      gridspec_kw={"height_ratios": [2.2, 1]})
    else:
        fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax2 = None
    ax.plot(k_values, twss, "o-", color=_GROUP_CYCLE[0], markersize=5)
    if twss_sd is not None:
        ax.errorbar(k_values, twss, yerr=twss_sd, fmt="none", ecolor=NEUTRAL,
                    elinewidth=1.1, capsize=3, zorder=2)
        ax.text(0.99, 0.97, "error bars: SD of TWSS over 20 single-start k-means runs",
                transform=ax.transAxes, ha="right", va="top", fontsize=SMALL, color=NEUTRAL)
    top = max(np.asarray(twss) + (np.asarray(twss_sd) if twss_sd is not None else 0))
    for k, t in zip(k_values, twss):
        ax.annotate(f"{t:.1f}" if t >= 1 else f"{t:.2f}", (k, t), xytext=(5, 5),
                    textcoords="offset points", ha="left", fontsize=TICK,
                    color=_GROUP_CYCLE[0])
    ax.axvline(optimal_k, color=ALARM, linestyle="--", linewidth=1.4)
    ax.annotate(f"TWSS elbow at k = {optimal_k}", xy=(optimal_k, top * 0.62),
                xytext=(6, 0), textcoords="offset points",
                fontsize=SMALL, color=ALARM, va="center")
    ax.set_ylabel("TWSS\n(total within-cluster\nsum of squares)")
    ax.set_title("Choosing the cluster count", loc="left")
    ax.set_ylim(0, top * 1.15)
    if ax2 is not None:
        ks, sil = zip(*silhouette)
        best = ks[int(np.argmax(sil))]
        ax2.plot(ks, sil, "s-", color=NEUTRAL, markersize=4)
        ax2.axvline(optimal_k, color=ALARM, linestyle="--", linewidth=1.4)
        ax2.annotate(f"silhouette peak at k = {best}", (best, max(sil)), xytext=(9, 4),
                     textcoords="offset points", fontsize=SMALL, color=NEUTRAL,
                     ha="left", va="bottom")
        ax2.set_ylabel("Silhouette")
        lo, hi = min(sil), max(sil); pad = (hi - lo) * 0.25 or 0.05
        ax2.set_ylim(lo - pad, hi + 2.2 * pad)
        ax2.set_xlabel("Clusters (k)"); ax2.set_xticks(k_values)
    else:
        ax.set_xlabel("Clusters (k)"); ax.set_xticks(k_values)
    fig.tight_layout()
    save(fig, outdir, filename)




def kmeans_clustering(X_cluster, cluster_labels, true_groups, sample_names,
                      explained_ratio, optimal_k, n_dims, outdir,
                      filename="kmeans_clustering.png"):
    """Cluster assignment beside true groups, in the PC1-PC2 projection.

    Revisions: sample labels are collision-searched instead of all pinned at
    +6,+6; the dispersion ellipse is a covariance ellipse drawn only for
    clusters of 3 or more (the old one was axis-aligned from per-axis standard
    deviations and was drawn for pairs); and the panel titles say which space
    the clustering actually happened in, since the scatter is a 2-D projection
    of an n-dimensional result.
    """
    ev = np.asarray(explained_ratio, float) * 100
    cluster_labels = np.asarray(cluster_labels)
    true_groups = np.asarray(true_groups).astype(str)
    ccolors = _cluster_colors(optimal_k)
    gcmap = group_colors(sorted(set(true_groups)))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharex=True, sharey=True)

    for cid in range(optimal_k):
        m = cluster_labels == cid
        axes[0].scatter(X_cluster[m, 0], X_cluster[m, 1], s=80, alpha=0.9,
                        color=ccolors[cid], edgecolors="white", linewidths=1.0,
                        label=f"Cluster {cid + 1} (n={int(m.sum())}), TWSS "
                              f"{(((X_cluster[m, :2] - X_cluster[m, :2].mean(0)) ** 2).sum(1)).mean():.2f}", zorder=3)
        _confidence_ellipse(axes[0], X_cluster[m, 0], X_cluster[m, 1], ccolors[cid])
    _sc = pd.DataFrame({"PC1": X_cluster[:, 0], "PC2": X_cluster[:, 1],
                        "Cluster": [f"Cluster {c + 1}" for c in cluster_labels],
                        "Sample_Type": true_groups})
    _draw_centroids(axes[0], group_twss(_sc, "PC1", "PC2", "Cluster"), "PC1", "PC2",
                    {f"Cluster {c + 1}": ccolors[c] for c in range(optimal_k)})
    _draw_centroids(axes[1], group_twss(_sc, "PC1", "PC2", "Sample_Type"), "PC1", "PC2", gcmap)

    for g in sorted(set(true_groups)):
        m = true_groups == g
        axes[1].scatter(X_cluster[m, 0], X_cluster[m, 1], s=80, alpha=0.9,
                        color=gcmap[g], edgecolors="white", linewidths=1.0,
                        label=f"{g} (n={int(m.sum())}), TWSS "
                              f"{(((X_cluster[m, :2] - X_cluster[m, :2].mean(0)) ** 2).sum(1)).mean():.2f}", zorder=3)
        _confidence_ellipse(axes[1], X_cluster[m, 0], X_cluster[m, 1], gcmap[g])

    axes[0].set_title(f"k-means assignment (k={optimal_k}, fitted in {n_dims}-D PCA space)",
                      loc="left")
    axes[1].set_title("Sample type as collected", loc="left")
    for ax in axes:
        ax.axhline(0, color=NEUTRAL, linewidth=0.7, alpha=0.35, zorder=0)
        ax.axvline(0, color=NEUTRAL, linewidth=0.7, alpha=0.35, zorder=0)
        ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)")
        ax.margins(0.16)
        ax.legend(loc="best", fontsize=SMALL)
    axes[0].set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    fig.tight_layout()
    for ax in axes:
        _label_points(ax, X_cluster[:, 0], X_cluster[:, 1], sample_names,
                      fontsize=TICK, max_labels=8)
    save(fig, outdir, filename)


def centroid_distance(distances, sample_names, cluster_labels, true_groups,
                      reference_cluster, optimal_k, n_dims, outdir,
                      filename="kmeans_centroid_distance.png"):
    """Distance of each sample to the reference cluster centroid, as a lollipop.

    Filled bars encode a ratio to a baseline; a distance has no meaningful
    zero-length baseline here, so the bar is replaced by a stem and a dot (the
    small-n convention) and the samples keep the sorted order that makes a
    cluster plateau visible.
    """
    distances = np.asarray(distances, float)
    order = np.argsort(distances)
    d, names = distances[order], np.asarray(sample_names)[order]
    cl, grp = np.asarray(cluster_labels)[order], np.asarray(true_groups).astype(str)[order]
    ccolors = _cluster_colors(optimal_k)

    fig, ax = plt.subplots(figsize=(6.6, max(3.0, 0.26 * len(names))))
    y = np.arange(len(names))[::-1]
    ax.hlines(y, 0, d, color=NEUTRAL, linewidth=0.9, alpha=0.55, zorder=2)
    for cid in range(optimal_k):
        m = cl == cid
        if m.any():
            ax.scatter(d[m], y[m], s=52, color=ccolors[cid], zorder=3,
                       edgecolors="white", linewidths=0.6,
                       label=f"Cluster {cid + 1}" + (" (reference)" if cid == reference_cluster else ""))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ({g})" for n, g in zip(names, grp)])
    ax.set_xlabel(f"Euclidean distance to the cluster-{reference_cluster + 1} centroid "
                  f"({n_dims}-D PCA space)")
    ax.set_title("Distance to the reference cluster centroid", loc="left")
    ax.text(0.0, 1.005, "exploratory: distances use the k-means result only, no group labels",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.set_xlim(0, d.max() * 1.18)
    ax.set_ylim(-0.8, len(names) - 0.2)
    ax.legend(loc="upper right")
    save(fig, outdir, filename)


def lda_decision_boundary(model, X, y, y_pred, explained_ratio, outdir,
                          filename="lda_decision_boundary.png",
                          cv_accuracy=None, resub_accuracy=None, sample_names=None,
                          cv_sd=None):
    """LDA boundary in the first two components, titled with honest accuracy.

    Revisions: the title carried "Test Accuracy" from a single
    ``train_test_split`` of ~20 samples, which moves by tens of percent with the
    random seed; it now reports cross-validated accuracy (passed in) with the
    resubstitution figure beside it, and states n. Misclassified samples keep a
    distinct marker but are no longer the only thing an alarm colour is spent
    on.
    """
    ev = np.asarray(explained_ratio, float) * 100
    y = np.asarray(y).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    groups = sorted(set(y))
    cmap = group_colors(groups)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    note_components = None
    if X.shape[1] == 2:
        pad = 1.0
        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 250),
            np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 250))
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        lookup = {c: i for i, c in enumerate(model.classes_)}
        Zn = np.array([lookup[v] for v in Z]).reshape(xx.shape)
        ax.contourf(xx, yy, Zn, levels=np.arange(-0.5, len(model.classes_)),
                    colors=[cmap.get(str(c), NEUTRAL) for c in model.classes_],
                    alpha=0.13, zorder=0)
    else:
        note_components = X.shape[1]

    for g in groups:
        ok = (y == g) & (y_pred == y)
        bad = (y == g) & (y_pred != y)
        if ok.any():
            ax.scatter(X[ok, 0], X[ok, 1], s=85, color=cmap[g], edgecolors="white",
                       linewidths=1.0, label=f"{g} (n={int((y == g).sum())})", zorder=3)
        if bad.any():
            ax.scatter(X[bad, 0], X[bad, 1], s=110, color=cmap[g], marker="X",
                       edgecolors=ALARM, linewidths=1.6, zorder=4,
                       label="misclassified" if g == groups[0] or
                       "misclassified" not in ax.get_legend_handles_labels()[1] else None)

    _sc = pd.DataFrame({"PC1": X[:, 0], "PC2": X[:, 1], "Sample_Type": y})
    _draw_centroids(ax, group_twss(_sc), "PC1", "PC2", cmap, annotate=False)
    bits = [f"n = {len(y)}"]
    if cv_accuracy is not None:
        bits.append(f"cross-validated accuracy {cv_accuracy * 100:.0f}%"
                    + (f" \u00b1 {cv_sd * 100:.0f}% SD" if cv_sd is not None else ""))
    if resub_accuracy is not None:
        bits.append(f"resubstitution {resub_accuracy * 100:.0f}%")
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    if note_components:
        bits = list(bits) + [
            f"boundary not drawn, model uses {note_components} components"]
    ax.set_title("Linear discriminant classification", loc="left")
    ax.text(0.0, 1.005, " \u00b7 ".join(bits), transform=ax.transAxes,
            fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.margins(0.1)
    ax.legend(loc="best")
    if sample_names is not None:
        _label_points(ax, X[:, 0], X[:, 1], sample_names, fontsize=TICK, max_labels=8)
    save(fig, outdir, filename)


def lda_probabilities(y_true, y_proba, classes, outdir,
                      filename="lda_probability_distributions.png"):
    """Per-class predicted probability, one dot per sample.

    Replaces a 20-bin histogram of ~20 samples - at that n a histogram is
    mostly empty bins and the bar heights are 1s and 2s. Each panel now shows
    every sample as a point positioned by its predicted probability, grouped by
    the class it actually belongs to, so over- and under-confidence are visible
    sample by sample.
    """
    y_true = np.asarray(y_true).astype(str)
    classes = [str(c) for c in classes]
    groups = sorted(set(y_true))
    cmap = group_colors(groups)
    n = len(classes)

    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.3), sharey=True, squeeze=False)
    rng = np.random.default_rng(2)
    for i, cls in enumerate(classes):
        ax = axes[0][i]
        probs = y_proba[:, i] * 100
        for gi, g in enumerate(groups):
            m = y_true == g
            ax.scatter(probs[m], np.full(m.sum(), gi) + rng.uniform(-0.14, 0.14, m.sum()),
                       s=46, color=cmap[g], edgecolors="white", linewidths=0.5, zorder=3)
            if m.sum() > 1:
                ax.errorbar(probs[m].mean(), gi + 0.3, xerr=probs[m].std(ddof=1), fmt="D",
                            color="black", markersize=4, ecolor="black", elinewidth=1.0,
                            capsize=3, zorder=4)
        ax.axvline(50, color=NEUTRAL, linestyle=":", linewidth=1.0, zorder=1)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups if i == 0 else [])
        ax.set_xlim(-4, 104)
        ax.set_ylim(-0.6, len(groups) - 0.4)
        ax.set_xlabel(f"P(predicted = {cls}) %")
        ax.set_title(cls, loc="left", fontsize=SMALL)
    axes[0][0].set_ylabel("Sample type as collected")
    fig.suptitle("Predicted class probability per sample (diamond: group mean \u00b1 SD)",
                 x=0.01, ha="left", fontsize=BASE)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, outdir, filename)


def marker_lollipop(marker_df, n_tests, outdir, filename="marker_compounds.png",
                    n_show=20, group_sizes=None, p_col="p_value_vs_rest",
                    group_col="Highest_In_Group", title=None):
    """Candidate group-specific compounds ranked by evidence.

    Three corrections to the previous version of this figure:

    * The title claimed "Marker Compound Candidates (Bonferroni-corrected)"
      while *no* compound cleared the threshold - a reader skimming the slide
      takes away the opposite of the result. The title now states the outcome,
      and the count that clears each correction is printed on the figure.
    * Benjamini-Hochberg FDR is shown next to Bonferroni. At 55 tests on 20
      samples, family-wise control is so conservative that nothing can clear
      it; FDR is the correction a reviewer expects for a discovery screen.
    * A one-sided Mann-Whitney U on groups this small has a hard floor on the
      p-value it can return (1/C(n_in+n_out, n_in)). Several compounds tying at
      exactly that floor looks like identical evidence but is a sample-size
      ceiling, so the floor is drawn as its own reference line.
    """
    top = marker_df.head(n_show).copy()
    top["neg_log10_p"] = -np.log10(top[p_col])
    top = top.iloc[::-1]

    groups = sorted(marker_df[group_col].astype(str).unique())
    cmap = group_colors(groups)

    bonf_alpha = 0.05 / n_tests
    bonf_line = -np.log10(bonf_alpha)
    fdr = _bh_fdr(marker_df[p_col].values)
    n_fdr = int(np.nansum(fdr < 0.05))
    n_bonf = int((marker_df[p_col] < bonf_alpha).sum())
    fdr_crit = marker_df[p_col].values[fdr < 0.05]
    fdr_line = -np.log10(fdr_crit.max()) if fdr_crit.size else None

    floor_line = None
    if group_sizes:
        floors = [_min_attainable_p(n, sum(group_sizes.values()) - n)
                  for n in group_sizes.values()]
        floors = [f for f in floors if np.isfinite(f)]
        if floors:
            floor_line = -np.log10(max(floors))

    fig, ax = plt.subplots(figsize=(7.0, max(3.4, 0.30 * len(top))))
    y = np.arange(len(top))
    ax.hlines(y, 0, top["neg_log10_p"], color=NEUTRAL, linewidth=0.9, alpha=0.5, zorder=2)
    for g in groups:
        m = top[group_col].astype(str) == g
        if m.any():
            ax.scatter(top.loc[m, "neg_log10_p"], y[m.values], s=52, color=cmap[g],
                       edgecolors="white", linewidths=0.6, zorder=3,
                       label=f"highest in {g}")

    ax.axvline(bonf_line, color=ALARM, linestyle="--", linewidth=1.4, zorder=1)
    ax.annotate(f"Bonferroni\n{n_bonf} of {n_tests} clear it", (bonf_line, len(top) - 0.6),
                xytext=(4, 0), textcoords="offset points", fontsize=SMALL,
                color=ALARM, va="top")
    if fdr_line is not None:
        ax.axvline(fdr_line, color=NEUTRAL, linestyle="-.", linewidth=1.2, zorder=1)
        ax.annotate(f"BH-FDR 5%\n{n_fdr} clear it", (fdr_line, 0.4), xytext=(4, 0),
                    textcoords="offset points", fontsize=SMALL, color=NEUTRAL, va="bottom")
    if floor_line is not None:
        ax.axvline(floor_line, color=NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)
        ax.annotate("smallest p these\ngroup sizes allow", (floor_line, len(top) - 0.6),
                    xytext=(-4, 0), textcoords="offset points", fontsize=SMALL,
                    color=NEUTRAL, va="top", ha="right")

    ax.set_yticks(y)
    ax.set_yticklabels([shorten(c, 34) for c in top["Compound"]])
    ax.set_xlabel("Evidence for group-specific elevation, \u2212log\u2081\u2080(p), one-sided Mann-Whitney U")
    if title is None:
        title = (f"No compound separates a group after correction for {n_tests} tests"
                 if n_fdr == 0 and n_bonf == 0 else
                 f"{max(n_fdr, n_bonf)} compound(s) survive multiple-testing correction")
    ax.set_title(title, loc="left")
    ax.set_xlim(0, max(top["neg_log10_p"].max(), bonf_line) * 1.22)
    ax.set_ylim(-0.8, len(top) - 0.2)
    ax.legend(loc="lower right")
    save(fig, outdir, filename)
    return {"n_bonferroni": n_bonf, "n_fdr": n_fdr, "bonferroni_alpha": bonf_alpha}


def top_marker_per_group(top_per_group, n_tests, outdir,
                         filename="top_marker_per_group.png",
                         p_col="p_value_vs_rest", group_col="Highest_In_Group"):
    """The single best candidate for each group, with fold change annotated."""
    t = top_per_group.copy()
    t["neg_log10_p"] = -np.log10(t[p_col])
    groups = sorted(t[group_col].astype(str).unique())
    cmap = group_colors(groups)
    bonf_line = -np.log10(0.05 / n_tests)

    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(t) + 1.9))
    y = np.arange(len(t))[::-1]
    ax.hlines(y, 0, t["neg_log10_p"], color=NEUTRAL, linewidth=1.0, alpha=0.5, zorder=2)
    ax.scatter(t["neg_log10_p"], y, s=60, zorder=3, edgecolors="white", linewidths=0.6,
               color=[cmap[str(g)] for g in t[group_col]])
    for yi, (_, row) in zip(y, t.iterrows()):
        ci = (f" (95% CI {row['FC_CI_low']:.1f} to {row['FC_CI_high']:.1f})"
              if "FC_CI_low" in row and np.isfinite(row["FC_CI_low"]) else "")
        fct = (f"{row['Fold_Change']:.1f}\u00d7{ci}" if np.isfinite(row["Fold_Change"])
               else "absent in every other group")
        ax.annotate(fct, (row["neg_log10_p"], yi),
                    xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=SMALL, color=NEUTRAL)
    ax.axvline(bonf_line, color=ALARM, linestyle="--", linewidth=1.4)
    ax.annotate("Bonferroni", (bonf_line, y.max()), xytext=(4, 0),
                textcoords="offset points", fontsize=SMALL, color=ALARM, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{shorten(r['Compound'], 30)}\n{r[group_col]}"
                        for _, r in t.iterrows()])
    ax.set_xlabel("Evidence for group-specific elevation, \u2212log\u2081\u2080(p)")
    ax.set_title("Best candidate compound for each sample type", loc="left")
    ax.text(0.0, 1.005, "annotation: fold change versus all other groups pooled",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.set_xlim(0, max(t["neg_log10_p"].max(), bonf_line) * (1.75 if "FC_CI_low" in t else 1.3))
    ax.set_ylim(-0.7, len(t) - 0.3)
    save(fig, outdir, filename)


def compound_by_group(df_normalized, compound, group_col, outdir, filename,
                      title=None, note=None):
    """One compound across groups: bar = group mean, error bar = SD, points = collections.

    Bars carry the mean and the standard deviation because the spread between
    collections is part of the result. The individual collections are drawn as
    open circles on top so the bar never hides how few points it summarises.
    """
    groups = sorted(df_normalized[group_col].astype(str).unique())
    cmap = group_colors(groups)
    rng = np.random.default_rng(3)

    fig, ax = plt.subplots(figsize=(1.15 * len(groups) + 2.4, 3.6))
    for gi, g in enumerate(groups):
        vals = df_normalized.loc[
            df_normalized[group_col].astype(str) == g, compound].astype(float).values
        if vals.size == 0:
            ax.annotate("n.d.", (gi, 0), ha="center", va="bottom",
                        fontsize=SMALL, color=NEUTRAL)
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        ax.bar(gi, mean, width=0.6, color=cmap[g], edgecolor="none", zorder=2)
        if sd > 0:
            ax.errorbar(gi, mean, yerr=sd, fmt="none", ecolor=NEUTRAL,
                        elinewidth=1.4, capsize=5, capthick=1.4, zorder=5)
        ax.scatter(gi + rng.uniform(-0.16, 0.16, vals.size), vals, s=42,
                   facecolors="white", edgecolors=NEUTRAL, linewidths=1.0, zorder=6)
        ax.annotate(f"{mean:.4f}", (gi + 0.33, mean + sd), ha="left", va="center",
                    fontsize=SMALL, color=NEUTRAL, xytext=(3, 0),
                    textcoords="offset points", zorder=7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.05)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.18)
    ax.set_ylabel("TIC-normalised abundance")
    ax.set_title(title or f"{compound} by sample type", loc="left")
    ax.text(0.0, 1.005,
            note or "bars are group means with standard deviation; circles are individual collections",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    save(fig, outdir, filename)



def all_compounds_by_group(df_normalized, compounds, group_col, outdir, filename,
                           title=None, n_show=25):
    """Mean abundance per compound by group, as readable horizontal rows.

    The previous version put all retained compounds on the x-axis of a 20-inch
    figure with names rotated 75 degrees at 7 pt and truncated to 28
    characters: unreadable at any print size, and the long tail of
    near-zero compounds occupied most of the width. Compounds now run down the
    y-axis with room for their names, ranked by peak group mean, and the figure
    shows the top *n_show* with the remainder summarised in one row so nothing
    is silently dropped.
    """
    groups = sorted(df_normalized[group_col].astype(str).unique())
    cmap = group_colors(groups)
    means = df_normalized.groupby(df_normalized[group_col].astype(str))[list(compounds)].mean()
    sds = df_normalized.groupby(df_normalized[group_col].astype(str))[list(compounds)].std(ddof=1)
    ranked = means.max(axis=0).sort_values(ascending=False)

    shown = list(ranked.index[:n_show])
    rest = list(ranked.index[n_show:])
    rows = shown + ([f"remaining {len(rest)} compounds (summed)"] if rest else [])

    fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.28 * len(rows) + 1.0)))
    y = np.arange(len(rows))[::-1]
    h = 0.78 / len(groups)
    for gi, g in enumerate(groups):
        vals = [means.loc[g, c] for c in shown]
        errs = [sds.loc[g, c] for c in shown]
        if rest:
            sub = df_normalized.loc[df_normalized[group_col].astype(str) == g, rest].sum(axis=1)
            vals.append(float(sub.mean())); errs.append(float(sub.std(ddof=1)))
        off = (gi - (len(groups) - 1) / 2) * h
        ax.barh(y + off, vals, height=h, color=cmap[g], edgecolor="white",
                linewidth=0.4, label=f"{g}", zorder=3)
        _e = np.nan_to_num(errs); _v = np.asarray(vals, float)
        ax.errorbar(_v, y + off, xerr=[np.minimum(_e, _v), _e], fmt="none", ecolor=NEUTRAL,
                    elinewidth=0.8, capsize=1.6, zorder=4)

    ax.set_yticks(y)
    labels = [shorten(c, 38) for c in shown] + ([rows[-1]] if rest else [])
    ax.set_yticklabels(labels)
    if rest:
        ax.get_yticklabels()[-1].set_color(NEUTRAL)
        ax.get_yticklabels()[-1].set_style("italic")
    ax.set_xlabel("Mean TIC-normalised abundance (error bars: SD across collections)")
    ax.set_title(title or f"Compound abundance by sample type "
                          f"({len(compounds)} compounds retained)", loc="left")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(left=0)
    ax.legend(title="Sample type", loc="lower right")
    save(fig, outdir, filename)


def classify_compound(name):
    """Coarse chemical class from a NIST library name.

    Name-pattern heuristic, not a structural lookup - kept identical in
    behaviour to the inline version so class assignments do not shift between
    the old figures and the new ones.
    """
    n = str(name).lower()
    if 'ester' in n or 'acrylate' in n or 'salicylate' in n or re.search(r'\bacetate\b', n):
        return 'Esters'
    if 'aldehyde' in n or re.search(r'[a-z]anal(?:-|,|\s|$)', n):
        return 'Aldehydes'
    if 'furanone' in n or re.search(r'[a-z](?:an|en)one(?:-|,|\s|$)', n) or n.endswith('one'):
        return 'Ketones'
    if re.search(r'[a-z]ol(?:-|,|\s|$)', n) and 'acetylene' not in n:
        return 'Alcohols'
    if 'acid' in n:
        return 'Carboxylic Acids'
    if 'nitrile' in n:
        return 'Nitriles'
    if 'urea' in n:
        return 'Amides/Urea'
    if 'amino' in n or 'amine' in n:
        return 'Amines'
    if 'thio' in n or 'sulfide' in n or 'mercaptan' in n:
        return 'Sulfur Compounds'
    if 'selenide' in n:
        return 'Organoselenium'
    if 'silox' in n or 'silane' in n or 'silanol' in n:
        return 'Siloxanes'
    if re.search(r'(ane|ene|yne)(?:-|,|\s|$)', n) or 'limonene' in n or 'squalene' in n:
        return 'Hydrocarbons'
    return 'Other/Unclassified'


def compound_class_by_group(df_normalized, compounds, group_col, outdir, filename,
                            title=None):
    """Abundance rolled up into coarse chemical classes, by group."""
    classes = {c: classify_compound(c) for c in compounds}
    names = sorted(set(classes.values()))
    groups = sorted(df_normalized[group_col].astype(str).unique())
    cmap = group_colors(groups)

    totals = pd.DataFrame(index=df_normalized.index)
    for cls in names:
        cols = [c for c in compounds if classes[c] == cls]
        totals[cls] = df_normalized[cols].sum(axis=1)
    totals["_g"] = df_normalized[group_col].astype(str).values
    stats_ = totals.groupby("_g")[names].mean()
    sd_ = totals.groupby("_g")[names].std(ddof=1)
    order = stats_.max(axis=0).sort_values(ascending=False).index.tolist()
    counts = {cls: sum(1 for c in compounds if classes[c] == cls) for cls in order}

    fig, ax = plt.subplots(figsize=(7.4, max(3.0, 0.34 * len(order) + 1.0)))
    y = np.arange(len(order))[::-1]
    h = 0.78 / len(groups)
    for gi, g in enumerate(groups):
        off = (gi - (len(groups) - 1) / 2) * h
        ax.barh(y + off, stats_.loc[g, order].values, height=h, color=cmap[g],
                edgecolor="white", linewidth=0.4, label=g, zorder=3)
        _v = stats_.loc[g, order].values.astype(float); _e = np.nan_to_num(sd_.loc[g, order].values.astype(float))
        ax.errorbar(_v, y + off,
                    xerr=[np.minimum(_e, _v), _e], fmt="none",
                    ecolor=NEUTRAL, elinewidth=0.8, capsize=1.6, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{cls}  (n={counts[cls]})" for cls in order])
    ax.set_xlabel("Mean TIC-normalised abundance, summed within class (error bars: SD)")
    ax.set_title(title or "Abundance by chemical class", loc="left")
    ax.text(0.0, 1.005, "classes inferred from NIST library names - approximate",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(left=0)
    ax.legend(title="Sample type", loc="lower right")
    save(fig, outdir, filename)
    return pd.DataFrame({"Compound": list(compounds),
                         "Class": [classes[c] for c in compounds]})


def voc_load_with_stats(load_by_sample, group_of_sample, outdir, filename,
                        pvalues=None, title="Total VOC load by sample type",
                        ylabel="Total VOC load (blank-normalised)"):
    """Total VOC load per group with the individual samples drawn.

    *load_by_sample* is a Series indexed by sample name; *group_of_sample* maps
    sample name to group. *pvalues* is an optional list of
    (group_a, group_b, p) for the comparisons worth annotating - at most three,
    since a full pairwise matrix of brackets is unreadable.
    """
    s = pd.Series(load_by_sample).astype(float)
    g = pd.Series(group_of_sample).astype(str).reindex(s.index)
    groups = sorted(g.unique())
    cmap = group_colors(groups)
    rng = np.random.default_rng(4)

    fig, ax = plt.subplots(figsize=(1.2 * len(groups) + 2.6, 3.8))
    for gi, grp in enumerate(groups):
        vals = s[g == grp].values
        ax.scatter(gi + rng.uniform(-0.14, 0.14, vals.size), vals, s=50,
                   color=cmap[grp], edgecolors="white", linewidths=0.5, zorder=3)
        ax.hlines(np.median(vals), gi - 0.3, gi + 0.3, color=cmap[grp],
                  linewidth=2.4, zorder=4)
        ax.annotate(f"n={vals.size}", (gi, 0), xytext=(0, -22),
                    textcoords="offset points", ha="center", fontsize=TICK,
                    color=NEUTRAL, annotation_clip=False)

    if pvalues:
        span = s.max() - s.min()
        for i, (a, b, p) in enumerate(list(pvalues)[:3]):
            xa, xb = groups.index(str(a)), groups.index(str(b))
            yy = s.max() + span * (0.10 + 0.13 * i)
            ax.plot([xa, xa, xb, xb], [yy - span * 0.02, yy, yy, yy - span * 0.02],
                    color=NEUTRAL, linewidth=1.0)
            star = "n.s." if p >= 0.05 else ("*" if p >= 0.01 else "**")
            ax.annotate(f"{star}  p={p:.3g}", ((xa + xb) / 2, yy), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=SMALL,
                        color=NEUTRAL)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.margins(y=0.18)
    save(fig, outdir, filename)


def classification_validation(results, outdir, filename="classification_validation.png",
                              title="Classifier accuracy against a permuted-label null"):
    """Observed cross-validated accuracy versus a label-permutation null.

    *results* is a list of dicts with keys: label, cv_accuracy, null_scores
    (array), n_classes, chance (optional). One row per model, so the 4-group
    and 2-group Running models can be read side by side - the point being that
    a high accuracy on 20 samples means little until you can see what shuffled
    labels achieve on the same data.
    """
    fig, axes = plt.subplots(len(results), 1, figsize=(7.4, 2.8 * len(results)),
                             squeeze=False, sharex=True)
    for i, res in enumerate(results):
        ax = axes[i][0]
        null = np.asarray(res["null_scores"], float) * 100
        obs = res["cv_accuracy"] * 100
        chance = res.get("chance", 1.0 / res["n_classes"]) * 100
        pperm = (np.sum(null >= obs) + 1) / (null.size + 1)

        ax.hist(null, bins=np.linspace(0, 100, 26), color=NEUTRAL, alpha=0.35,
                zorder=2, label="permuted labels")
        ax.axvline(chance, color=NEUTRAL, linestyle=":", linewidth=1.2, zorder=3)
        ax.axvline(obs, color=ALARM, linestyle="-", linewidth=1.8, zorder=4)
        sdtxt = ""
        if res.get("cv_sd") is not None:
            ytop = ax.get_ylim()[1]
            ax.errorbar(obs, ytop * 0.12, xerr=res["cv_sd"] * 100, fmt="o", color=ALARM,
                        ecolor=ALARM, elinewidth=1.4, capsize=5, markersize=5, zorder=5)
            sdtxt = f" \u00b1 {res['cv_sd'] * 100:.0f}% SD"
        ax.annotate(f"observed {obs:.0f}%{sdtxt}\n(error bar: SD across CV repeats)\npermutation p = {pperm:.3f}",
                    (max(obs, obs + (res.get('cv_sd') or 0) * 100), ax.get_ylim()[1] * 0.95), xytext=(8, 0),
                    textcoords="offset points", fontsize=SMALL, color=ALARM, va="top")
        ax.annotate(f"chance {chance:.0f}%", (chance, ax.get_ylim()[1] * 0.75),
                    xytext=(-6, 0), textcoords="offset points", fontsize=SMALL,
                    color=NEUTRAL, va="center", ha="right")
        ax.set_ylabel("Permutations")
        ax.set_title(res["label"], loc="left", fontsize=SMALL)
        if i == 0:
            ax.legend(loc="upper left")
    axes[-1][0].set_xlabel("Cross-validated accuracy (%)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=BASE)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, outdir, filename)


def _bar_sd_points(ax, groups, values_by_group, cmap, fmt="{:.2f}", rng_seed=5):
    """Shared convention: bar = mean, error bar = SD, open circles = individual values."""
    rng = np.random.default_rng(rng_seed)
    for gi, g in enumerate(groups):
        vals = np.asarray(values_by_group[g], float)
        mean = float(vals.mean()); sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        ax.bar(gi, mean, width=0.6, color=cmap[g], edgecolor="none", zorder=2)
        if sd > 0:
            ax.errorbar(gi, mean, yerr=sd, fmt="none", ecolor=NEUTRAL, elinewidth=1.4,
                        capsize=5, capthick=1.4, zorder=5)
        ax.scatter(gi + rng.uniform(-0.16, 0.16, vals.size), vals, s=40, facecolors="white",
                   edgecolors=NEUTRAL, linewidths=1.0, zorder=6)
        ax.annotate(fmt.format(mean), (gi + 0.33, mean + sd), ha="left", va="center",
                    fontsize=SMALL, color=NEUTRAL, xytext=(3, 0), textcoords="offset points")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.05); ax.set_ylim(bottom=0); ax.margins(y=0.18)


def _pairwise_p_text(values_by_group, groups):
    """Kruskal-Wallis across all groups (or Mann-Whitney for two), as a subtitle string."""
    from scipy import stats as _st
    arrs = [np.asarray(values_by_group[g], float) for g in groups]
    if len(groups) == 2:
        p = _st.mannwhitneyu(arrs[0], arrs[1], alternative="two-sided").pvalue
        return f"Mann-Whitney U, two-sided: p = {p:.3g}", p
    p = _st.kruskal(*arrs).pvalue
    return f"Kruskal-Wallis across {len(groups)} groups: p = {p:.3g}", p


def twss_by_group(tw, outdir, filename="pca_group_twss.png", xpc="PC1", ypc="PC2"):
    """Frobenius et al. (2026) mean TWSS per sample type, with SD and every sample.

    Bar = mean squared distance of a group's samples to the group centroid in
    the (xpc, ypc) plane (the 'mean TWSS' of Frobenius Eq. 3); error bar = SD of
    those squared distances; circles = each sample's squared distance.
    Smaller means a tighter, more chemically consistent group.
    """
    groups = list(tw["Group"])
    cmap = group_colors(sorted(groups))
    vals = dict(zip(tw["Group"], tw["sq_distances"]))
    fig, ax = plt.subplots(figsize=(1.15 * len(groups) + 2.6, 3.7))
    _bar_sd_points(ax, groups, vals, cmap)
    ax.set_ylabel(f"Squared distance to group centroid\n({xpc}-{ypc} plane)")
    ax.set_title("Within-group spread in PCA space (mean TWSS)", loc="left")
    txt, _ = _pairwise_p_text(vals, groups)
    ax.text(0.0, 1.005, f"bar: mean TWSS (Frobenius et al. 2026, Eq. 3), error bar: SD, circles: samples; {txt}",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    save(fig, outdir, filename)


def unique_compounds_per_tube(wide, compound_cols, group_col, outdir,
                              filename="unique_compounds_per_tube.png", stage=""):
    """Number of distinct compounds detected in each tube, by sample type (Frobenius Fig. 2A analogue).

    Counts any compound with a non-zero peak area after the cleanup stage named
    in *stage*. Bar = mean, error bar = SD, circles = tubes. Frobenius et al.
    used box plots; bars with SD and every tube follow this thesis convention.
    """
    X = wide[list(compound_cols)].apply(pd.to_numeric, errors="coerce").fillna(0)
    counts = (X > 0).sum(axis=1)
    grp = wide[group_col].astype(str)
    groups = sorted(grp.unique())
    cmap = group_colors(groups)
    vals = {g: counts[grp == g].values for g in groups}
    fig, ax = plt.subplots(figsize=(1.15 * len(groups) + 2.6, 3.7))
    _bar_sd_points(ax, groups, vals, cmap, fmt="{:.0f}")
    ax.set_ylabel("Distinct compounds detected per tube")
    ax.set_title("Chemical complexity of each breath collection", loc="left")
    txt, p = _pairwise_p_text(vals, groups)
    ax.text(0.0, 1.005, f"{stage}; bar: mean, error bar: SD, circles: tubes; {txt}",
            transform=ax.transAxes, fontsize=SMALL, color=NEUTRAL, va="bottom")
    save(fig, outdir, filename)
    return pd.DataFrame({"Sample": wide["Sample Name"].values if "Sample Name" in wide else wide.index,
                         "Group": grp.values, "n_compounds": counts.values})


def cosine_distance_heatmap(df_normalized, compounds, group_col, outdir,
                            filename="cosine_distance_groups.png"):
    """Cosine distance between sample types (Frobenius et al. 2026, Fig. 6 analogue).

    Left: distance between group mean profiles, D = 1 - U.V / (|U| |V|), as in
    Frobenius. Right: mean +/- SD of the distance over every pair of individual
    tubes (diagonal: pairs within the same group), so each cell carries its
    spread. 0 = identical composition, 1 = no shared compounds.
    """
    groups = sorted(df_normalized[group_col].astype(str).unique())
    X = df_normalized[list(compounds)].to_numpy(float)
    grp = df_normalized[group_col].astype(str).to_numpy()
    def cosd(u, v):
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        return np.nan if nu == 0 or nv == 0 else 1 - float(u @ v) / (nu * nv)
    G = len(groups)
    prof = np.full((G, G), np.nan); mean_ = np.full((G, G), np.nan); sd_ = np.full((G, G), np.nan)
    rows = []
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            prof[i, j] = cosd(X[grp == a].mean(0), X[grp == b].mean(0))
            ia, ib = np.where(grp == a)[0], np.where(grp == b)[0]
            d = [cosd(X[p], X[q]) for p in ia for q in ib if (p < q if a == b else True)]
            d = np.asarray([x for x in d if np.isfinite(x)])
            if d.size:
                mean_[i, j], sd_[i, j] = d.mean(), (d.std(ddof=1) if d.size > 1 else 0.0)
            rows.append({"Group_A": a, "Group_B": b, "profile_cosine_distance": prof[i, j],
                         "pairwise_mean": mean_[i, j], "pairwise_sd": sd_[i, j], "n_pairs": int(d.size)})
    fig, axes = plt.subplots(1, 2, figsize=(4.2 * 2 + 1.4, 4.0))
    vmax = np.nanmax([np.nanmax(prof), np.nanmax(mean_)])
    for ax, M, ttl, S in [(axes[0], prof, "Group mean profiles (Frobenius)", None),
                          (axes[1], mean_, "Individual tube pairs, mean \u00b1 SD", sd_)]:
        im = ax.imshow(M, cmap="RdBu", vmin=0, vmax=max(vmax, 1e-6))
        for i in range(G):
            for j in range(G):
                if np.isfinite(M[i, j]):
                    s = f"{M[i, j]:.2f}" if S is None else f"{M[i, j]:.2f}\n\u00b1{S[i, j]:.2f}"
                    ax.text(j, i, s, ha="center", va="center", fontsize=SMALL,
                            color="white" if M[i, j] < 0.25 * vmax or M[i, j] > 0.8 * vmax else "black")
        ax.set_xticks(range(G)); ax.set_xticklabels(groups, rotation=30, ha="right")
        ax.set_yticks(range(G)); ax.set_yticklabels(groups)
        ax.set_title(ttl, loc="left", fontsize=SMALL)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="Cosine distance (0 = identical)")
    fig.suptitle("Compositional similarity between sample types", x=0.01, y=1.04, ha="left", fontsize=BASE)
    save(fig, outdir, filename)
    return pd.DataFrame(rows)


def lda_probability_figures(probs, outdir):
    """Two views of the out-of-fold LDA probabilities (after Stamatis and
    Barsanti 2022, Figs. 12 and 14-16).

    lda_probability_bars.png: horizontal bars, one group of bars per collection,
    one bar per class. lda_probability_by_sample.png: stacked bars of
    probability % against sample number, with the true class as a coloured
    strip under each bar and a cross over misclassified collections. Returns the
    table sorted and numbered as plotted.
    """
    classes = [c for c in probs.columns if c not in ("Sample", "TrueClass", "Predicted", "correct")]
    classes = sorted(classes, key=lambda c: (not str(c).startswith("Pre"), str(c)))
    rank = {c: i for i, c in enumerate(classes)}
    df = (probs.assign(_k=probs["TrueClass"].map(rank))
          .sort_values(["_k", "Sample"]).drop(columns="_k").reset_index(drop=True))
    df.insert(0, "Sample_no", np.arange(1, len(df) + 1))
    cm = group_colors(list(classes))
    n = len(df)

    h = 0.8 / len(classes)
    fig, ax = plt.subplots(figsize=(6.6, 0.30 * n + 1.4))
    yy = np.arange(n)[::-1]
    for j, c in enumerate(classes):
        ax.barh(yy + (j - (len(classes) - 1) / 2) * h, df[c], height=h, color=cm[c], label=c)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{k}. {s} ({t})" for k, s, t in zip(df.Sample_no, df.Sample, df.TrueClass)],
                       fontsize=TICK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability %")
    ax.axvline(50, color="0.6", lw=0.8, ls=":")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "lda_probability_bars.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bottom = np.zeros(n)
    for c in classes:
        ax.bar(x, df[c], bottom=bottom, color=cm[c], width=0.7, label=c)
        bottom += df[c].to_numpy()
    for xi, t, ok in zip(x, df["TrueClass"], df["correct"]):
        ax.add_patch(plt.Rectangle((xi - 0.35, -9), 0.7, 5, color=cm[t], clip_on=False))
        if not ok:
            ax.text(xi, 103, "\u00d7", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x)
    ax.set_xlim(0.4, n + 0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Probability %")
    ax.set_xlabel("Sample #", labelpad=14)
    ax.text(0.4, -8, "true", ha="right", va="center", fontsize=TICK, color="0.35")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "lda_probability_by_sample.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df
