"""
breath_pipeline.py - the breath-VOC cleaning and analysis pipeline, once.

Ported from the single 2,100-line cell that was duplicated across
Hospital_Controls.ipynb, 20260806_Running.ipynb and
20260806_Running_All_Breath.ipynb. The cleaning and statistics are the same
operations in the same order with the same thresholds; what changed:

1. Ingestion keeps every physical sample. The Running batch is split over two
   exports whose replicate numbering restarts, so three samples (PostL2,
   PostU1, PreU2) were colliding in the long-to-wide pivot and being dropped by
   aggfunc='first'. See breath_figs.load_peak_tables.
2. Paths resolve by searching upward for the Data directory instead of a
   hard-coded '../Data/', which broke when the notebooks moved into
   Code/Analysis Library and again when Data was reorganised into
   Running/ Air_Sources/ Hospital Controls/.
3. The air-source background reference can pool several batches.
4. Classification is validated by cross-validation with feature selection
   INSIDE the folds, plus a label-permutation null. The previous
   train_test_split reported a "test accuracy" from one 70/30 split of ~20
   samples; worse, the 5 compounds were chosen by ANOVA on all samples before
   the split, so the held-out samples had already influenced which features
   the model saw. Both effects inflate the number.

The grouping rule is a config switch, so the 4-group (Pre_U/Pre_L/Post_U/
Post_L) and 2-group (Pre/Post) analyses are the same code path.
"""

from __future__ import annotations

import os
import warnings
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (LeaveOneOut, RepeatedStratifiedKFold, cross_validate,
                                     cross_val_score, cross_val_predict,
                                     permutation_test_score)

import breath_figs as bf

BLEED_COMPOUNDS = {
    "Silanediol, dimethyl-",
    "Cyclotrisiloxane, hexamethyl-",
    "Cyclotetrasiloxane, octamethyl-",
    "Silanol, trimethyl-",
    "Methyltris(trimethylsiloxy)silane",
}

METADATA_COLS = ["Sample Name", "Sample_ID", "Position", "Replicate", "Group"]


@dataclass
class Config:
    """Every threshold the pipeline applies, in one place."""
    data_dir: str
    label: str = "analysis"
    group_mode: str = "phase_airway"      # 'phase_airway' -> Pre_U/.., 'phase' -> Pre/Post
    air_source_paths: tuple = ()
    background_types: tuple = ("MGA",)       # the subject inhaled medical-grade air (MGA) through the
                                             # ReCIVA, so the MGA tubes are the blank; ambient (A) and
                                             # zero-air-generator (ZAG) samples are not used
    background_mode: str = "lod"          # 'lod' (blank mean + n_sd x SD), 'ratio', or 'blacklist'
    background_ratio: float = 3.0         # for 'ratio': keep if breath mean >= this x air mean
    background_n_sd: float = 3.0          # for 'lod': keep if breath mean > blank mean + this x blank SD
    rt_tolerance: float = 0.3             # minutes, for D/L isomer merging
    match_factor_min: float = 70.0
    min_replicates: int = 3               # Stamatis & Barsanti (2022)
    max_missing_pct: float = 50.0         # assessed within each group
    n_features: int = 5                   # the paper used 5
    n_features_viz: int = 20
    n_features_abundance: int = 10
    exclude_groups: tuple = ("B",)        # instrument blanks
    variance_target: float = 80.0         # % cumulative variance for PCA/k-means/LDA
    random_state: int = 42
    cv_repeats: int = 10                  # repeats of stratified k-fold
    n_permutations: int = 200             # label permutations for the null


def find_elbow(k_values, twss_values):
    """k whose TWSS point is farthest from the line joining the first and last."""
    k = np.asarray(k_values, float)
    t = np.asarray(twss_values, float)
    p1, p2 = np.array([k[0], t[0]]), np.array([k[-1], t[-1]])
    v = p2 - p1
    n = np.linalg.norm(v)
    d = [abs(v[0] * (p1[1] - tt) - v[1] * (p1[0] - kk)) / n for kk, tt in zip(k, t)]
    return int(k[int(np.argmax(d))])


# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------

def air_abundance(paths, types=("MGA",)):
    """Mean Component Area per compound across the air-source sample types.

    Used by the 'ratio' background mode. A blacklist asks only whether a
    compound was ever seen in air; this asks how much of it was there, which is
    the comparison that matters when breath and room air share most of their
    compound list and differ in concentration.
    """
    frames = []
    for p in paths:
        air = pd.read_csv(p, encoding="latin-1", low_memory=False)
        air["Air_Sample_Type"] = air["File Name"].str.extract(
            r"^([A-Za-z]+)\d*\.D$", expand=False)
        frames.append(air[air["Air_Sample_Type"].isin(list(types))])
    allair = pd.concat(frames, ignore_index=True)
    return allair.groupby("Compound Name")["Component Area"].mean()


def air_blank_matrix(paths, types=("MGA",)):
    """Compound x air-sample matrix of Component Area, zero-filled.

    A compound that was not picked in a given air sample is recorded as zero,
    not as missing. That is what a blank means: the instrument looked and found
    nothing. Averaging only over the air samples where a compound happened to be
    detected inflates the blank level and discards real breath signal.
    """
    frames = []
    for p in paths:
        air = pd.read_csv(p, encoding="latin-1", low_memory=False)
        air["Air_Sample_Type"] = air["File Name"].str.extract(
            r"^([A-Za-z]+)\d*\.D$", expand=False)
        air = air[air["Air_Sample_Type"].isin(list(types))].copy()
        air["_src"] = os.path.basename(str(p))
        air["_sample"] = air["_src"] + "::" + air["File Name"].astype(str)
        frames.append(air)
    allair = pd.concat(frames, ignore_index=True)
    mat = (allair.pivot_table(index="Compound Name", columns="_sample",
                              values="Component Area", aggfunc="sum")
           .fillna(0.0))
    return mat


def air_blank_threshold(paths, types=("MGA",), n_sd=3.0):
    """Per-compound detection threshold: blank mean + n_sd x blank SD.

    This is the IUPAC limit-of-detection convention applied to the air samples
    as the blank. Returns a Series indexed by compound name, and the number of
    air samples the statistics were computed over.
    """
    mat = air_blank_matrix(paths, types)
    thr = mat.mean(axis=1) + n_sd * mat.std(axis=1, ddof=1)
    return thr, mat.shape[1]


def merge_dl_isomers(df, rt_tolerance, verbose=True):
    """Fold D-/L- prefixed names into the base name when they co-elute.

    Chirality is not resolved on this column, so "D-Limonene" and "Limonene"
    at the same retention time are one peak reported twice.
    """
    rt = df.groupby("Compound Name")["Component RT"].mean()
    names = set(rt.index)
    rename = {}
    for name in names:
        m = re.match(r"^(D|L)-(.+)$", name)
        if not m:
            continue
        base = m.group(2)
        for cand in ({base, f"D-{base}", f"L-{base}"} & names) - {name}:
            if abs(rt[name] - rt[cand]) <= rt_tolerance:
                rename[name] = base
                break
    if not rename:
        if verbose:
            print("  no D/L isomer duplicates within RT tolerance")
        return df

    if verbose:
        print(f"  merging {len(rename)} D/L isomer label(s): "
              + ", ".join(f"{k!r}->{v!r}" for k, v in sorted(rename.items())))
    out = df.copy()
    out["Compound Name"] = out["Compound Name"].replace(rename)

    affected = set(rename.values())
    dup = out["Compound Name"].isin(affected) & out.duplicated(
        subset=["Sample Name", "Compound Name"], keep=False)
    if dup.any():
        other = [c for c in out.columns if c not in
                 ("Sample Name", "Compound Name", "Component Area",
                  "Component RT", "Match Factor")]
        agg = {c: "first" for c in other}
        agg.update({"Component Area": "sum", "Component RT": "mean",
                    "Match Factor": "mean"})
        collapsed = (out[dup].groupby(["Sample Name", "Compound Name"], as_index=False)
                     .agg(agg))
        out = pd.concat([out[~dup], collapsed], ignore_index=True)
        if verbose:
            print(f"  summed {int(dup.sum())} row(s) that became duplicates after merging")
    return out


def assign_groups(sample_names, group_mode):
    """Parse sample labels into Sample_ID / Position / Replicate / Group.

    Running labels: Pre|Post + U|L + collection index, optionally suffixed
    '-1'/'-2' by the loader where the same label occurs in two exports.
    Pre/Post is before/after the run; U/L is upper/lower airway.
    """
    rows = []
    for name in sample_names:
        phase, airway, rep = bf.parse_running_name(name)
        if phase is None:
            rows.append((None, None, None, str(name)))
            continue
        group = f"{phase}_{airway}" if group_mode == "phase_airway" else phase
        rows.append((phase, airway, rep, group))
    return pd.DataFrame(rows, columns=["Sample_ID", "Position", "Replicate", "Group"])


def clean(cfg, verbose=True):
    """Load -> isomer merge -> bleed -> air background -> match factor ->
    pivot -> group filter -> missingness -> TIC normalise."""
    out = {}
    print(f"[{cfg.label}] loading")
    paths = bf.find_peak_tables(cfg.data_dir)
    raw, prov = bf.load_peak_tables(paths, verbose=verbose)
    out["provenance"] = prov
    out["raw_for_chromatogram"] = raw.copy()

    print(f"[{cfg.label}] cleaning")
    n0 = len(raw)
    raw = merge_dl_isomers(raw, cfg.rt_tolerance, verbose=verbose)

    before = len(raw)
    raw = raw[~raw["Compound Name"].isin(BLEED_COMPOUNDS)].copy()
    print(f"  removed {before - len(raw):,} column-bleed rows")

    if cfg.air_source_paths and cfg.background_mode == "blacklist":
        background = bf.background_compound_set(list(cfg.air_source_paths),
                                               cfg.background_types, verbose=verbose)
        before = len(raw)
        raw = raw[~raw["Compound Name"].isin(background)].copy()
        print(f"  removed {before - len(raw):,} air-background rows "
              f"(blacklist: any compound ever seen in {'+'.join(cfg.background_types)})")
        out["background_compounds"] = background
    elif cfg.air_source_paths and cfg.background_mode == "ratio":
        air_mean = air_abundance(cfg.air_source_paths, cfg.background_types)
        breath_mean = raw.groupby("Compound Name")["Component Area"].mean()
        shared = breath_mean.index.intersection(air_mean.index)
        ratio = (breath_mean.loc[shared] / air_mean.loc[shared]).replace([np.inf], np.nan)
        drop = set(ratio[ratio < cfg.background_ratio].index)
        before = len(raw)
        raw = raw[~raw["Compound Name"].isin(drop)].copy()
        print(f"  removed {before - len(raw):,} air-background rows "
              f"(ratio: breath mean area < {cfg.background_ratio:g}x air mean area; "
              f"{len(drop)} of {len(shared)} shared compounds dropped, "
              f"{len(breath_mean) - len(shared)} compounds absent from air kept)")
        out["background_compounds"] = drop
        out["background_ratio_table"] = ratio.sort_values()
    elif cfg.air_source_paths and cfg.background_mode == "lod":
        thr, n_air = air_blank_threshold(cfg.air_source_paths,
                                         cfg.background_types, cfg.background_n_sd)
        breath_mean = raw.groupby("Compound Name")["Component Area"].mean()
        shared = breath_mean.index.intersection(thr.index)
        drop = set(breath_mean.loc[shared][breath_mean.loc[shared] <= thr.loc[shared]].index)
        before = len(raw)
        raw = raw[~raw["Compound Name"].isin(drop)].copy()
        print(f"  removed {before - len(raw):,} air-background rows "
              f"(LOD: breath mean area <= blank mean + {cfg.background_n_sd:g} SD "
              f"over {n_air} air samples; {len(drop)} of {len(shared)} shared "
              f"compounds dropped, {len(breath_mean) - len(shared)} compounds "
              f"absent from air kept)")
        out["background_compounds"] = drop
        out["background_lod_table"] = pd.DataFrame({
            "breath_mean_area": breath_mean.reindex(thr.index),
            "blank_threshold": thr}).sort_values("blank_threshold")

    avg = (raw.groupby(["Sample Name", "Compound Name"])["Match Factor"]
           .mean().reset_index(name="avg_mf"))
    avg["keep"] = avg["avg_mf"] >= cfg.match_factor_min
    before = len(raw)
    raw = raw.merge(avg[["Sample Name", "Compound Name", "keep"]],
                    on=["Sample Name", "Compound Name"], how="left")
    raw = raw[raw["keep"]].drop(columns=["keep"]).copy()
    print(f"  match factor >= {cfg.match_factor_min:g}: removed "
          f"{before - len(raw):,} low-confidence rows")
    out["cleaned_long"] = raw

    wide = (raw.pivot_table(index="Compound Name", columns="Sample Name",
                            values="Component Area", aggfunc="first")
            .T.reset_index())
    wide.columns.name = None
    wide.columns = ["Sample Name"] + [str(c) for c in wide.columns[1:]]

    meta = assign_groups(wide["Sample Name"], cfg.group_mode)
    for c in meta.columns:
        wide[c] = meta[c].values
    unparsed = wide.loc[wide["Sample_ID"].isna(), "Sample Name"].tolist()
    if unparsed:
        print(f"  WARNING unparsed sample labels: {unparsed}")

    voc = [c for c in wide.columns if c not in METADATA_COLS]
    wide[voc] = wide[voc].apply(pd.to_numeric, errors="coerce")
    voc = wide[voc].select_dtypes(include=[np.number]).columns.tolist()
    wide = wide[METADATA_COLS + voc]

    if cfg.exclude_groups:
        before = len(wide)
        wide = wide[~wide["Group"].isin(cfg.exclude_groups)].copy()
        if before - len(wide):
            print(f"  excluded {before - len(wide)} sample(s) in groups {cfg.exclude_groups}")

    counts = wide["Group"].value_counts()
    valid = counts[counts >= cfg.min_replicates].index
    dropped = sorted(set(counts.index) - set(valid))
    filtered = wide[wide["Group"].isin(valid)].copy()
    if dropped:
        print(f"  dropped groups with < {cfg.min_replicates} collections: {dropped}")
    print(f"  samples retained: {len(filtered)} in {len(valid)} group(s)")

    voc_cols = [c for c in filtered.columns if c not in METADATA_COLS]
    parts = []
    for _, g in filtered.groupby("Group"):
        nan_pct = g[voc_cols].isna().mean() * 100
        cleaned_g = g.copy()
        bad = nan_pct[nan_pct > cfg.max_missing_pct].index
        good = nan_pct[nan_pct <= cfg.max_missing_pct].index
        cleaned_g[bad] = np.nan
        cleaned_g[good] = cleaned_g[good].fillna(0)
        parts.append(cleaned_g)
    full_clean = pd.concat(parts, axis=0).sort_index().dropna(axis=1, how="all")
    compounds = [c for c in full_clean.columns if c not in METADATA_COLS]
    full_clean[compounds] = full_clean[compounds].fillna(0)
    print(f"  compounds: {len(voc_cols)} -> {len(compounds)} after per-group "
          f"missingness filter (<= {cfg.max_missing_pct:g}%)")

    tic = full_clean[compounds].sum(axis=1)
    empty = tic == 0
    if empty.any():
        # A sample detecting none of the retained compounds cannot be TIC
        # normalised (0/0) and carries no information. This happens when the
        # background rule has stripped the compound list down far enough that
        # whole samples are left with nothing - a signal in its own right.
        names = full_clean.loc[empty, "Sample Name"].tolist()
        print(f"  WARNING {int(empty.sum())} sample(s) detected none of the "
              f"{len(compounds)} retained compounds and were dropped before "
              f"normalisation: {names}")
        full_clean = full_clean[~empty].copy()
        tic = tic[~empty]
        out["dropped_empty_samples"] = names
    norm = full_clean.copy()
    norm[compounds] = full_clean[compounds].div(tic, axis=0)

    out.update({"wide": wide, "filtered": filtered, "clean": full_clean,
                "normalized": norm, "compounds": compounds,
                "group_counts": norm["Group"].value_counts().sort_index()})
    print(f"  final: {norm.shape[0]} samples x {len(compounds)} compounds; groups "
          + ", ".join(f"{k}={v}" for k, v in out['group_counts'].items()))
    return out


# --------------------------------------------------------------------------
# selection, ordination, clustering, classification
# --------------------------------------------------------------------------

def analyse(cfg, cleaned, verbose=True):
    """F-ratio selection -> PCA -> k-means -> LDA -> marker screen."""
    res = dict(cleaned)
    norm = cleaned["normalized"]
    compounds = cleaned["compounds"]

    X = norm[compounds].values
    y = norm["Group"].astype(str).values
    res["X_raw"], res["y"] = X, y
    res["sample_names"] = norm["Sample Name"].values

    X_scaled = StandardScaler().fit_transform(X)
    f_stats, p_vals = f_classif(X_scaled, y)
    f_df = (pd.DataFrame({"Compound": compounds, "F-ratio": f_stats, "p-value": p_vals})
            .sort_values("F-ratio", ascending=False).reset_index(drop=True))
    res["f_df"] = f_df
    res["top_compounds"] = f_df.head(cfg.n_features)["Compound"].tolist()
    res["top_compounds_viz"] = f_df.head(cfg.n_features_viz)["Compound"].tolist()
    print(f"[{cfg.label}] F-ratio: {int((f_df['p-value'] < 0.05).sum())}/{len(f_df)} "
          f"compounds at p<0.05 uncorrected; selected top {cfg.n_features}")

    # abundance ranking, pooled over Pre/Post regardless of grouping mode
    pooled = norm[norm["Sample_ID"].isin(["Pre", "Post"])]
    by_phase = pooled.groupby("Sample_ID")[compounds].mean()
    res["max_abundance"] = by_phase.max(axis=0)
    res["top_abundance"] = (res["max_abundance"].sort_values(ascending=False)
                            .head(cfg.n_features_abundance).index.tolist())
    res["abundance_by_phase"] = by_phase

    idx = [compounds.index(c) for c in res["top_compounds"]]
    X_sel = X_scaled[:, idx]
    res["X_selected"] = X_sel

    n_max = min(X_sel.shape)
    pca = PCA(n_components=n_max).fit(X_sel)
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    k80 = int(np.argmax(cumvar >= cfg.variance_target) + 1)
    X_pca = pca.transform(X_sel)
    pca_df = pd.DataFrame(X_pca, columns=[f"PC{i+1}" for i in range(X_pca.shape[1])])
    pca_df["Sample_Type"] = y
    pca_df["Sample_Name"] = res["sample_names"]
    res.update({"pca": pca, "X_pca": X_pca, "pca_df": pca_df, "cumvar": cumvar,
                "n_components_80": k80,
                "n_components_kaiser": int(np.sum(pca.explained_variance_ > 1)),
                "loadings": pd.DataFrame(pca.components_.T,
                                         columns=[f"PC{i+1}" for i in range(X_pca.shape[1])],
                                         index=res["top_compounds"])})
    print(f"[{cfg.label}] PCA: PC1 {pca.explained_variance_ratio_[0]*100:.1f}%, "
          f"{k80} component(s) reach {cfg.variance_target:g}% "
          f"(Kaiser: {res['n_components_kaiser']})")

    X_cluster = X_pca[:, :k80]
    k_max = min(10, X_cluster.shape[0])
    twss, sil = [], []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, random_state=cfg.random_state, n_init=10).fit(X_cluster)
        twss.append(km.inertia_)
        if k > 1:
            sil.append((k, silhouette_score(X_cluster, km.labels_)))
    optimal_k = find_elbow(list(range(1, k_max + 1)), twss)
    km = KMeans(n_clusters=optimal_k, random_state=cfg.random_state, n_init=10)
    labels = km.fit_predict(X_cluster)
    res.update({"X_cluster": X_cluster, "twss": twss, "silhouette_curve": sil,
                "optimal_k": optimal_k, "kmeans": km, "cluster_labels": labels,
                "k_values": list(range(1, k_max + 1)),
                "cluster_confusion": pd.crosstab(y, labels + 1,
                                                 rownames=["Sample type"], colnames=["Cluster"])})
    if optimal_k > 1:
        res["silhouette"] = silhouette_score(X_cluster, labels)
        res["calinski"] = calinski_harabasz_score(X_cluster, labels)
        print(f"[{cfg.label}] k-means: elbow k={optimal_k} "
              f"(silhouette {res['silhouette']:.3f}); known sample types: {len(set(y))}")

    sizes = pd.Series(labels).value_counts()
    ref = int(sizes.idxmax())
    res["reference_cluster"] = ref
    res["centroid_distances"] = np.linalg.norm(X_cluster - km.cluster_centers_[ref], axis=1)

    # --- classification -------------------------------------------------
    X_for_cls = X_pca[:, :k80]
    lda = LDA().fit(X_for_cls, y)
    res["lda"] = lda
    res["X_for_classification"] = X_for_cls
    res["y_pred"] = lda.predict(X_for_cls)
    res["y_pred_proba"] = lda.predict_proba(X_for_cls)
    res["resub_accuracy"] = float(lda.score(X_for_cls, y))
    res.update(cross_validate_classifier(cfg, X, y, verbose=verbose))

    res["lda_results"] = pd.DataFrame({
        "Sample": res["sample_names"],
        "True_Sample_Type": y,
        "Predicted_Sample_Type": res["y_pred"],
        "Predicted_CV": res["cv_predictions"],
    }).join(pd.DataFrame(res["y_pred_proba"] * 100,
                         columns=[f"{c}_Probability_%" for c in lda.classes_]))

    res["marker_df"], res["marker_meta"] = marker_screen(norm, compounds)
    return res


def cross_validate_classifier(cfg, X, y, verbose=True):
    """Leave-one-out and repeated stratified CV of the whole modelling chain.

    Standardisation, ANOVA feature selection and PCA are refit inside every
    fold. Selecting the 5 compounds on all samples first - as the notebooks
    did before cross-validating - lets the held-out sample influence which
    features exist, which is why a 5-feature model on 20 samples could report
    near-perfect accuracy.

    PCA inside the folds keeps components to cfg.variance_target, the same rule
    as the reported model (it previously kept min(k, 2), so the four-group CV
    scored a 2-PC model while the reported LDA used 3 PCs).
    """
    y = np.asarray(y).astype(str)
    classes, counts = np.unique(y, return_counts=True)
    k_feat = min(cfg.n_features, X.shape[1])
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k_feat)),
        # Same rule as the reported model: keep components to variance_target
        # (80%), chosen inside each fold from that fold's training data only.
        ("pca", PCA(n_components=cfg.variance_target / 100.0, svd_solver="full")),
        ("lda", LDA()),
    ])

    loo = cross_val_score(pipe, X, y, cv=LeaveOneOut())
    out = {"cv_accuracy_loo": float(np.mean(loo)),
           "cv_predictions": cross_val_predict(pipe, X, y, cv=LeaveOneOut()),
           "chance_rate": float(counts.max() / counts.sum()),
           "n_classes": int(len(classes))}

    n_splits = int(min(5, counts.min()))
    if n_splits >= 2:
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=cfg.cv_repeats,
                                     random_state=cfg.random_state)
        cvres = cross_validate(pipe, X, y, cv=cv, return_estimator=True)
        scores = cvres["test_score"]
        out["cv_accuracy_mean"] = float(scores.mean())
        out["cv_accuracy_sd"] = float(scores.std())
        out["cv_fold_scores"] = scores
        out["cv_pcs_per_fold"] = np.array(
            [est.named_steps["pca"].n_components_ for est in cvres["estimator"]])
        obs, perm, pval = permutation_test_score(
            pipe, X, y, cv=cv, n_permutations=cfg.n_permutations,
            random_state=cfg.random_state, n_jobs=1)
        out.update({"perm_observed": float(obs), "perm_scores": perm,
                    "perm_pvalue": float(pval), "cv_n_splits": n_splits})
    if verbose:
        msg = (f"[{cfg.label}] classification: LOO accuracy "
               f"{out['cv_accuracy_loo']*100:.0f}%")
        if "cv_accuracy_mean" in out:
            msg += (f", {n_splits}-fold x{cfg.cv_repeats} {out['cv_accuracy_mean']*100:.0f}%"
                    f" +/- {out['cv_accuracy_sd']*100:.0f}%, permutation p="
                    f"{out['perm_pvalue']:.3f}")
        msg += f"; majority-class rate {out['chance_rate']*100:.0f}%"
        print(msg)
    return out


def lda_cv_probabilities(cfg, X, y):
    """Out-of-fold LDA class probabilities, averaged over the CV repeats.

    Each collection's probability comes only from models that did not see it:
    scaling, F-ratio selection, PCA (to cfg.variance_target) and LDA are refit
    on the training folds of the same repeated stratified k-fold scheme used for
    the reported accuracy, and the test-fold probabilities are averaged over the
    cfg.cv_repeats repeats. This is the cross-validated counterpart of the
    probability plots in Stamatis and Barsanti (2022), Figs. 12 and 14-16,
    whose probabilities came from an independent test set.
    """
    y = np.asarray(y).astype(str)
    classes, counts = np.unique(y, return_counts=True)
    X = np.asarray(X, float)
    n_splits = int(min(5, counts.min()))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=cfg.cv_repeats,
                                 random_state=cfg.random_state)
    total = np.zeros((len(y), len(classes)))
    seen = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=min(cfg.n_features, X.shape[1]))),
            ("pca", PCA(n_components=cfg.variance_target / 100.0, svd_solver="full")),
            ("lda", LDA()),
        ]).fit(X[tr], y[tr])
        cols = [list(pipe.classes_).index(c) for c in classes]
        total[te] += pipe.predict_proba(X[te])[:, cols]
        seen[te] += 1
    prob = total / seen[:, None] * 100.0
    out = pd.DataFrame(prob, columns=classes)
    out.insert(0, "TrueClass", y)
    out["Predicted"] = classes[prob.argmax(axis=1)]
    out["correct"] = out["Predicted"] == out["TrueClass"]
    return out


def marker_screen(norm, compounds):
    """One-sided Mann-Whitney U per compound: best group versus the rest.

    Adds Benjamini-Hochberg FDR alongside Bonferroni, and records the smallest
    p-value the test could return at these group sizes, which is the real
    ceiling on the evidence at this n.
    """
    rows = []
    for c in compounds:
        means = norm.groupby("Group")[c].mean()
        top = means.idxmax()
        a = norm.loc[norm["Group"] == top, c].values
        b = norm.loc[norm["Group"] != top, c].values
        other = b.mean() if b.size else np.nan
        p = stats.mannwhitneyu(a, b, alternative="greater")[1] if a.size and b.size else np.nan
        rows.append({"Compound": c, "Highest_In_Group": top, "Group_Mean": means[top],
                     "Other_Groups_Mean": other,
                     "Fold_Change": means[top] / other if other and other > 0 else np.inf,
                     "p_value_vs_rest": p, "n_in_group": a.size, "n_other": b.size})
    df = pd.DataFrame(rows)
    n = len(df)
    alpha = 0.05 / n
    df["p_value_bonferroni"] = (df["p_value_vs_rest"] * n).clip(upper=1.0)
    df["Significant_Bonferroni"] = df["p_value_vs_rest"] < alpha
    df["p_value_BH_FDR"] = bf._bh_fdr(df["p_value_vs_rest"].values)
    df["Significant_FDR_5pct"] = df["p_value_BH_FDR"] < 0.05
    df = df.sort_values("p_value_vs_rest").reset_index(drop=True)
    meta = {"n_tests": n, "bonferroni_alpha": alpha,
            "n_bonferroni": int(df["Significant_Bonferroni"].sum()),
            "n_fdr": int(df["Significant_FDR_5pct"].sum()),
            "group_sizes": norm["Group"].value_counts().to_dict()}
    print(f"  marker screen: {meta['n_bonferroni']} Bonferroni-significant, "
          f"{meta['n_fdr']} at BH-FDR 5%, of {n} compounds tested")
    return df, meta



# ---------------------------------------------------------------------------
# Uncertainty estimates used for error bars (added 2026-11-29)
# ---------------------------------------------------------------------------
def kmeans_twss_spread(X_cluster, k_values, n_runs=20, random_state=0):
    """SD of TWSS over n_runs single-start k-means fits for each k (elbow error bars)."""
    rng = np.random.RandomState(random_state)
    seeds = rng.randint(0, 10**6, n_runs)
    return np.array([np.std([KMeans(n_clusters=k, n_init=1, random_state=int(s))
                             .fit(X_cluster).inertia_ for s in seeds], ddof=1)
                     for k in k_values])


def _stratified_resample(groups, rng):
    idx = []
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        idx.extend(rng.choice(m, size=m.size, replace=True))
    return np.array(idx)


def bootstrap_f_ratio(norm, compounds, n_boot=200, random_state=0):
    """Bootstrap 95% CI of each compound's F-ratio, resampling collections within group."""
    rng = np.random.default_rng(random_state)
    X = norm[list(compounds)].to_numpy(float); y = norm["Group"].astype(str).to_numpy()
    F = []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            ix = _stratified_resample(y, rng)
            F.append(f_classif(X[ix], y[ix])[0])
    F = np.asarray(F)
    lo, hi = np.nanpercentile(F, 2.5, axis=0), np.nanpercentile(F, 97.5, axis=0)
    return {c: (lo[i], hi[i]) for i, c in enumerate(compounds)}


def bootstrap_pca_variance(norm, compounds, n_boot=200, random_state=0):
    """Bootstrap 95% CI of the explained-variance ratio (%) per component."""
    rng = np.random.default_rng(random_state)
    X = norm[list(compounds)].to_numpy(float); y = norm["Group"].astype(str).to_numpy()
    n_comp = min(X.shape)
    out = []
    for _ in range(n_boot):
        Xb = X[_stratified_resample(y, rng)]
        sd = Xb.std(axis=0, ddof=0); keep = sd > 0
        if keep.sum() < 2:
            continue
        Z = (Xb[:, keep] - Xb[:, keep].mean(0)) / sd[keep]
        r = PCA().fit(Z).explained_variance_ratio_ * 100
        out.append(np.pad(r, (0, max(0, n_comp - r.size)))[:n_comp])
    out = np.asarray(out)
    return np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0)


def bootstrap_fold_change(norm, table, n_boot=1000, random_state=0):
    """Add FC_CI_low / FC_CI_high (bootstrap 95%) to a marker table; undefined (inf) stays NaN."""
    rng = np.random.default_rng(random_state)
    t = table.copy(); lo, hi = [], []
    for _, r in t.iterrows():
        a = norm.loc[norm["Group"] == r["Highest_In_Group"], r["Compound"]].to_numpy(float)
        b = norm.loc[norm["Group"] != r["Highest_In_Group"], r["Compound"]].to_numpy(float)
        fc = []
        for _ in range(n_boot):
            mb = rng.choice(b, b.size).mean()
            if mb > 0:
                fc.append(rng.choice(a, a.size).mean() / mb)
        if np.isfinite(r["Fold_Change"]) and len(fc) > 0.9 * n_boot:
            lo.append(np.percentile(fc, 2.5)); hi.append(np.percentile(fc, 97.5))
        else:
            lo.append(np.nan); hi.append(np.nan)
    t["FC_CI_low"], t["FC_CI_high"] = lo, hi
    return t


def render_all(cfg, cleaned, res, outdir):
    """Every figure for one analysis, in one call.

    The notebooks call this, and so does any scripted re-run, so what appears
    in the thesis is what the notebook produces.
    """
    ev = res["pca"].explained_variance_ratio_
    raw = cleaned["raw_for_chromatogram"]

    bf.sample_census(raw, outdir)

    bf.chromatogram(
        raw["Component RT"], raw["Component Area"], outdir,
        "chromatogram_before_cleanup.png",
        stage="Every peak the instrument picked, before cleanup",
        n_compounds=raw["Compound Name"].nunique(), n_peaks=len(raw),
        color=bf.RAW_PEAK, names=raw["Compound Name"].values)
    retained = (raw[raw["Compound Name"].isin(res["compounds"])]
                .groupby("Compound Name")
                .agg(RT=("Component RT", "mean"), Area=("Component Area", "mean")))
    bf.chromatogram(
        retained["RT"], retained["Area"], outdir, "chromatogram_after_cleanup.png",
        stage="Peaks surviving isomer merge, bleed, air background and match factor",
        n_compounds=len(retained), n_peaks=len(retained),
        color=bf.CLEAN_PEAK, names=retained.index.values)

    bf.compound_panels(res["normalized"], res["top_abundance"], "Group", outdir,
                       "top_10_vocs_by_abundance.png",
                       title=f"The {len(res['top_abundance'])} most abundant retained compounds")
    f_ci = bootstrap_f_ratio(res["normalized"], list(res["f_df"]["Compound"].head(20)))
    bf.f_ratio_analysis(res["f_df"], cfg.n_features, outdir, f_ci=f_ci)
    fmap = res["f_df"].set_index("Compound")["F-ratio"]
    bf.compound_panels(res["normalized"], res["top_compounds_viz"], "Group", outdir,
                       "top_20_vocs_individual_plots.png",
                       title=f"Top {len(res['top_compounds_viz'])} compounds by ANOVA F-ratio",
                       annotation={c: f"F = {fmap[c]:.1f}" for c in res["top_compounds_viz"]})

    bf.pca_variance(ev, res["n_components_80"], outdir,
                    ev_ci=bootstrap_pca_variance(res["normalized"], res["top_compounds"]))
    probs = lda_cv_probabilities(cfg, res["X_raw"], res["y"])
    probs.insert(0, "Sample", list(res["sample_names"]))
    probs = bf.lda_probability_figures(probs, outdir)
    probs.to_csv(os.path.join(outdir, "lda_cv_probabilities.csv"), index=False)
    res["lda_cv_probabilities"] = probs
    tw = bf.pca_scores(res["pca_df"], ev, outdir, "pca_pc1_vs_pc2.png", "PC1", "PC2",
                       title="Sample separation in the first two components")
    bf.twss_by_group(tw, outdir)
    res["group_twss"] = tw.drop(columns="sq_distances")
    res["group_twss"].to_csv(os.path.join(outdir, "group_twss.csv"), index=False)
    if res["X_pca"].shape[1] >= 4:
        bf.pca_scores(res["pca_df"], ev, outdir, "pca_pc1_vs_pc4.png", "PC1", "PC4",
                      title="PC1 against PC4")
    bf.pca_biplot(res["pca_df"], ev, res["loadings"], res["top_compounds"], outdir)

    bf.kmeans_elbow(res["k_values"], res["twss"], res["optimal_k"], outdir,
                    silhouette=res["silhouette_curve"],
                    twss_sd=kmeans_twss_spread(res["X_cluster"], res["k_values"],
                                               random_state=cfg.random_state))
    bf.kmeans_clustering(res["X_cluster"], res["cluster_labels"], res["y"],
                         res["sample_names"], ev, res["optimal_k"],
                         res["n_components_80"], outdir)
    bf.centroid_distance(res["centroid_distances"], res["sample_names"],
                         res["cluster_labels"], res["y"], res["reference_cluster"],
                         res["optimal_k"], res["n_components_80"], outdir)

    bf.lda_decision_boundary(res["lda"], res["X_for_classification"], res["y"],
                             res["y_pred"], ev, outdir,
                             cv_accuracy=res.get("cv_accuracy_mean"),
                             resub_accuracy=res["resub_accuracy"],
                             sample_names=res["sample_names"],
                             cv_sd=res.get("cv_accuracy_sd"))
    bf.lda_probabilities(res["y"], res["y_pred_proba"], res["lda"].classes_, outdir)
    if "perm_scores" in res:
        bf.classification_validation([{
            "label": f"{cfg.label}: {res['n_classes']} classes, n={len(res['y'])}",
            "cv_accuracy": res["cv_accuracy_mean"], "null_scores": res["perm_scores"],
            "n_classes": res["n_classes"], "chance": res["chance_rate"],
            "cv_sd": res.get("cv_accuracy_sd")}], outdir)

    bf.marker_lollipop(res["marker_df"], res["marker_meta"]["n_tests"], outdir,
                       group_sizes=res["marker_meta"]["group_sizes"])
    bf.top_marker_per_group(bootstrap_fold_change(res["normalized"],
                                                  top_marker_per_group(res["marker_df"])),
                            res["marker_meta"]["n_tests"], outdir)

    if "Limonene" in res["normalized"].columns:
        bf.compound_by_group(
            res["normalized"], "Limonene", "Group", outdir, "limonene_by_group.png",
            title="Limonene by sample type",
            note="D-Limonene and Limonene merged: one peak, chirality unresolved on this column")
    bf.all_compounds_by_group(res["normalized"], res["compounds"], "Group", outdir,
                              "all_compounds_abundance_by_group.png")
    classes = bf.compound_class_by_group(res["normalized"], res["compounds"], "Group",
                                         outdir, "compound_class_abundance_by_group.png")

    wide = cleaned["wide"]
    meta_cols = {"Sample Name", "Sample_ID", "Position", "Replicate", "Group"}
    res["unique_counts"] = bf.unique_compounds_per_tube(
        wide, [c for c in wide.columns if c not in meta_cols], "Group", outdir,
        stage="after isomer merge, bleed, air-blank and match-factor filters")
    res["unique_counts"].to_csv(os.path.join(outdir, "unique_compounds_per_tube.csv"), index=False)
    res["cosine"] = bf.cosine_distance_heatmap(res["normalized"], res["compounds"], "Group", outdir)
    res["cosine"].to_csv(os.path.join(outdir, "cosine_distance_groups.csv"), index=False)

    res["f_df"].to_csv(os.path.join(outdir, "f_ratio_table.csv"), index=False)
    res["marker_df"].to_csv(os.path.join(outdir, "marker_compounds_by_group.csv"), index=False)
    res["lda_results"].to_csv(os.path.join(outdir, "lda_classification_results.csv"), index=False)
    classes.to_csv(os.path.join(outdir, "compound_classes.csv"), index=False)
    summarise(cfg, res).to_csv(os.path.join(outdir, "analysis_summary.csv"), index=False)
    return classes


def summarise(cfg, res):
    """One-row summary of an analysis, for side-by-side comparison."""
    return pd.DataFrame([{
        "analysis": cfg.label,
        "grouping": cfg.group_mode,
        "background_mode": cfg.background_mode,
        "samples": len(res["y"]),
        "groups": res["n_classes"],
        "compounds_retained": len(res["compounds"]),
        "PC1_variance_pct": res["pca"].explained_variance_ratio_[0] * 100,
        "components_for_80pct": res["n_components_80"],
        "kmeans_k": res["optimal_k"],
        "silhouette": res.get("silhouette"),
        "resubstitution_accuracy": res["resub_accuracy"],
        "cv_accuracy": res.get("cv_accuracy_mean"),
        "cv_accuracy_sd": res.get("cv_accuracy_sd"),
        "permutation_p": res.get("perm_pvalue"),
        "majority_class_rate": res["chance_rate"],
        "markers_bonferroni": res["marker_meta"]["n_bonferroni"],
        "markers_fdr5pct": res["marker_meta"]["n_fdr"],
    }])


def top_marker_per_group(marker_df):
    return (marker_df.loc[marker_df.groupby("Highest_In_Group")["p_value_vs_rest"].idxmin()]
            .sort_values("Highest_In_Group").reset_index(drop=True))
