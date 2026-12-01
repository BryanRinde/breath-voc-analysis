# Equations behind each step

Numbers match the equations in Chapter 4.

**4.1 Total ion count normalisation.** $\tilde{x}_{ij} = x_{ij} / \sum_{j=1}^{p} x_{ij}$. Each peak area is divided by the total of all retained compounds in that collection, so every collection sums to one and differences in how much breath reached the tube cancel out.

**4.2 Blank threshold.** $T_c = \bar{a}_{c,\mathrm{MGA}} + 3\,s_{c,\mathrm{MGA}}$. Mean plus three standard deviations of compound c across the five MGA blanks (not detected = 0). A compound is kept when its mean breath area is above $T_c$.

**4.3 Standardisation.** $z_{ij} = (x_{ij} - \bar{x}_j)/s_j$. Puts every compound on the same scale (mean 0, SD 1) so large peaks do not dominate.

**4.4 F-ratio (one-way ANOVA).** $F = \dfrac{\sum_{k=1}^{K} n_k(\bar{x}_k-\bar{x})^2/(K-1)}{\sum_{k=1}^{K}\sum_{i\in k}(x_i-\bar{x}_k)^2/(N-K)}$. Between-group spread divided by within-group spread. Large F: the groups differ by more than their own scatter. The 5 largest are kept.

**4.5 Principal component score.** $PC_i = \sum_{j=1}^{m} w_{ij} z_j$. Each component is a weighted sum of the five standardised compounds; the weights (loadings) are chosen so PC1 carries the most variance, PC2 the most of what is left, and so on.

**4.6 Cumulative explained variance.** $EV_q = \sum_{i=1}^{q}\lambda_i / \sum_{i=1}^{m}\lambda_i \ge 0.80$. $\lambda_i$ is the variance of component i (its eigenvalue). Keep the fewest components that explain 80%.

**4.7 k-means.** $\arg\min_S \sum_{i=1}^{k}\sum_{x\in S_i}\lVert x-\mu_i\rVert^2$. Split the points into k groups so each point is as close as possible to its group centre $\mu_i$. The minimised quantity is the TWSS; plot TWSS against k and pick the elbow.

**4.8 Mean TWSS of a known group (Frobenius et al. 2026, Eq. 3).** $TWSS_g = \frac{1}{n_g}\sum_{j=1}^{n_g}\lVert q_j - c_g\rVert^2$. Average squared distance of a group's collections from its centroid in the PC1-PC2 plane. Small = tight group.

**4.9 LDA.** $\log P(y=k\mid x) = -\tfrac{1}{2}(x-\mu_k)^{T}\Sigma^{-1}(x-\mu_k) + \log\pi_k + C$. Each class is a normal distribution with its own mean $\mu_k$ and a shared covariance $\Sigma$; the score is high when x is close to the class mean (measured in units of the shared spread), plus the class's prior share $\pi_k$.

**4.10 Assignment.** $\hat{y} = \arg\max_k P(y=k\mid x)$. Pick the most probable class.

**4.11 Permutation p-value.** $p = \dfrac{1+\sum_{b=1}^{B}\mathbb{1}[Acc_b \ge Acc_{obs}]}{1+B}$. Shuffle the labels B = 200 times, re-run everything, and count how often shuffled labels do as well as the real ones.

**4.12 Mann-Whitney U.** $U = R_1 - n_1(n_1+1)/2$. Rank all collections together; $R_1$ is the rank sum of the highest group. U counts how often a collection from that group beats one from the rest.

**4.13 Multiple-testing correction.** Bonferroni $p_{Bonf} = \min(1, m\,p)$; Benjamini-Hochberg $q_{(i)} = \min_{j\ge i} m\,p_{(j)}/j$. With m compounds tested, Bonferroni guards against even one false positive; BH controls the expected fraction of false positives among those called significant.
