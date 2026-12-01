# breath-voc-analysis

Analysis code for Chapter 4 of the M.S. thesis of Bryan Rinde (University of California San Diego): *Use of Owlstone ReCIVA as a benchmark for further breath analysis by Chemical Ionization Mass Spectrometry (CIMS)*.

Breath was collected with an Owlstone ReCIVA onto Tenax TA thermal-desorption tubes and analysed by TD-GC-MS (Agilent single quadrupole, NIST library matching in Agilent Unknowns Analysis). This repository turns the exported peak tables into the figures and statistics reported in the thesis. The pattern recognition chain (F-ratio selection, PCA, k-means, LDA) follows Stamatis and Barsanti (2022), *Atmos. Meas. Tech.* 15, 2591-2606, doi:10.5194/amt-15-2591-2022, with cross-validation and a permutation test in place of an independent test set.

## Contents

| Path | What it is |
|---|---|
| `breath_voc/breath_pipeline.py` | Cleaning, feature selection, PCA, k-means, LDA, cross-validation, permutation test, marker screen. Every threshold lives in `Config`. |
| `breath_voc/breath_figs.py` | Every figure. |
| `notebooks/Running_4group.ipynb` | Four sample types (Pre_U, Pre_L, Post_U, Post_L). |
| `notebooks/Running_2group_AllBreath.ipynb` | Upper and lower airway pooled (Pre vs Post). |
| `scripts/thesis_figures.py` | Figures that combine both groupings (data-handling funnel, MGA blank fate, marker panels, Pre/Post correlation). |
| `docs/methods_math.md` | The equations behind each step, with plain-language explanations. |

## Pipeline

1. Read both instrument exports; repeated tube labels get a run suffix.
2. Merge D/L isomer labels that co-elute within 0.3 min.
3. Remove five named column-bleed siloxanes and silanols.
4. Medical-grade air (MGA) blank threshold: keep a compound when its mean breath area exceeds the MGA blank mean + 3 SD (absent = 0). The subject inhaled MGA through the ReCIVA, so only MGA tubes are blanks.
5. Match factor >= 70.
6. Sample-by-compound matrix; groups with at least 3 collections; keep compounds present in at least half of the collections of at least one group; zero-fill.
7. Normalise each collection to its total ion count.
8. Standardise, rank by one-way ANOVA F-ratio, keep the top 5.
9. PCA, keeping components to 80% cumulative variance.
10. k-means (TWSS elbow) as a quality check; mean TWSS per known group (Frobenius et al. 2026).
11. LDA with repeated stratified k-fold cross-validation (scaling, selection and PCA refit inside every fold), a 200-permutation label test and out-of-fold class probabilities.
12. Marker screen: one-sided Mann-Whitney U, Bonferroni and Benjamini-Hochberg.

## Running it

```
pip install -r requirements.txt
jupyter notebook notebooks/Running_2group_AllBreath.ipynb
python scripts/thesis_figures.py <project_root>
```

The notebooks expect the project layout `Data/Running/20260806_Running/` (peak tables) and `Data/Air_Sources/...` (blank tables). Set `BREATH_OUTPUT_DIR` to write figures somewhere other than `<data>/Outputs`.

## Data

The breath data are not included in this repository. [Add a data-availability statement here.]

## Citation

[Thesis citation to be added when published.]

## Licence

[Choose a licence before making the repository public, for example MIT.]
