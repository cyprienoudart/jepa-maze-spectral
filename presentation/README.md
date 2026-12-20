# Presentation: the spectral topology of a JEPA latent

The final deck of the jepa-maze-spectral mini-project, a text summary of it, and the source papers whose license allows redistribution.

| File | Content |
|---|---|
| [`jepa-maze-spectral-deck.pdf`](jepa-maze-spectral-deck.pdf) | Final deck, 49 slides, in French. Every slide with a number cites its source in the footer: the task and commit that reproduce it, or the section of the paper. |
| [`papers/damrich-2024-spectral-persistent-homology.pdf`](papers/damrich-2024-spectral-persistent-homology.pdf) | Damrich, Berens, Kobak, *Persistent Homology for High-dimensional Data Based on Spectral Methods*. CC BY 4.0, unchanged copy of arXiv:2311.03087. |
| [`papers/balestriero-2026-platonic-representation-jepa.pdf`](papers/balestriero-2026-platonic-representation-jepa.pdf) | Balestriero, LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. CC BY 4.0, unchanged copy of arXiv:2610.39302. |
| [`papers/jeon-2023-zadu.pdf`](papers/jeon-2023-zadu.pdf) | Jeon et al., *ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings*. CC BY-NC-ND 4.0, unchanged copy of arXiv:2308.00282, shared for non-commercial use. |

Not included, with the reason:

- Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, Yann LeCun. *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*. arXiv:2611.35007, 2026. <https://arxiv.org/abs/2611.35007>. Default arXiv license (non-exclusive license to distribute), which does not allow redistribution by third parties.
- Bastian Rieck, Heike Leitte. *Persistent Homology for the Evaluation of Dimensionality Reduction Schemes*. Computer Graphics Forum 34(3), 431–440, 2015. <https://doi.org/10.1111/cgf.12655>. Publisher copyright (Wiley); the authors host a copy at <https://bastian.rieck.me/research/EuroVis2015.pdf>.
- Luis Gustavo Nonato, Michaël Aupetit. *Multidimensional Projection for Visual Analytics: Linking Techniques with Distortions, Tasks, and Layout Enrichment*. IEEE TVCG 25(8), 2650–2673, 2019. <https://doi.org/10.1109/TVCG.2018.2846735>. Publisher copyright (IEEE).
- Sylvain Lespinats, Michaël Aupetit. *CheckViz: Sanity Check and Topological Clues for Linear and Non-Linear Mappings*. Computer Graphics Forum 30(1), 113–125, 2011. <https://doi.org/10.1111/j.1467-8659.2010.01835.x>. Publisher copyright (Wiley).

## The question

A small action-conditioned JEPA learns top-down mazes. Its latent has 32 dimensions and is noisy. Can we count the loops of the maze in it reliably, without sweeping the neighbour count k by hand, and without trusting a PCA or a UMAP read by eye? Three mazes: a **pillar** maze (one loop), a **U** maze (no loop, the negative control of every measure) and a **two-pillar** maze (two loops).

The question links three pillars: the PRH theorem (the optimum of a whitened JEPA is a spectral embedding, so a spectral distance should be the natural metric of its latent); Ren et al. (latent maps are judged on a PCA, a geodesic Spearman and jaggedness, but nothing counts holes); and the projection work of Michaël Aupetit (does a loop seen on a 2D map exist in the latent, and the other way round?).

## The papers and their ideas

- **Damrich, Berens, Kobak (main paper).** When data of low intrinsic dimension lives in high dimension with noise, all distances become alike and Rips persistent homology loses the loop: on a circle in R^50 the Euclidean score falls to zero near σ ≈ 0.2, and no Euclidean loop survives beyond 30 dimensions at σ = 0.25. Spectral distances on the symmetric kNN graph, the effective resistance (with a new closed-form correction) and the diffusion distance, damp the high-frequency eigenvectors where the noise lives. On a benchmark of 5 manifolds (n = 1,000, σ up to 0.35, 12 other distances), they beat the rest except on the torus; on 6 scRNA-seq datasets with a known cell cycle, spectral methods score highest on all 6. The authors recommend the corrected effective resistance.
- **Balestriero and LeCun (PRH).** A whitened JEPA has as minimizers exactly the spectral embedding of the positive-pair graph, up to a rotation (Proposition 1). For us, the geometry a JEPA learns is the bottom of that spectrum, so the natural distance of its latent is spectral. Action-conditioned JEPAs are outside the theorem: we test a prediction, not a consequence.
- **Ren et al.** Planning needs latent distance to follow progress to the goal (geometry) while useful factors stay readable (content). On PointMaze U-maze with hard goals, SVReg reaches geodesic ρ 0.85 and jaggedness J 1.51, against 0.68 and 5.03 for stop-gradient; Slow SVReg 0.89 and 1.29.
- **Rieck and Leitte.** Persistent homology to judge a dimensionality reduction: the persistence of a density on the Rips graph, compared between the original and each 2D embedding. On the "Swiss Hole", HLLE is closest, SPE last.
- **Nonato and Aupetit; CheckViz; ZADU.** Without measuring the distortions of a 2D map, nothing can be inferred from it. CheckViz colours false neighbours and missing neighbours on the map itself; ZADU computes 17 distortion measures (trustworthiness, continuity, MRRE, steadiness, cohesiveness and others).

## What we reproduced

Code rewritten from the paper, without copying the authors' code: the five manifolds sampled uniformly and embedded in R^50 with Gaussian noise on all coordinates, the score s_m with the 1.25 death / birth threshold, the naive and corrected resistance, diffusion and eigenmaps on a symmetric unweighted kNN graph (5.2, 5.3); n = 1,000, 3 seeds, 8 noise levels from 0 to 0.35, the authors' settings from their Table S1 (5.4). Then where the paper's choices come from: spectrum, k and t, the correction, distance concentration (5.5).

## Key numbers, paper against us

| | Paper | Us |
|---|---|---|
| Circle in R^50, Rips: σ where the score reaches 0 | 0.21 | 0.25 |
| Circle in R^50, resistance k = 100: score at σ = 0.25 | 1.00 | 0.94 (0.935 ± 0.017) |
| Circle in R^50, diffusion k = 15, t = 8: score at σ = 0.25 | 1.00 | 0.93 |
| Circle, σ = 0.25, Rips at d = 40 / 50 | 0.00 / 0.00 | 0.00 / 0.00 |
| Circle, σ = 0.25, resistance / diffusion at d = 50 | 0.95 / 0.90 | 0.94 / 0.88 |
| Figure 8a, all cells | | within ± 0.1 |
| Sphere H2, resistance k = 100, score at σ = 0.25 | 0.75 | 0.00 (still 0.00 at n = 1,000) |
| Torus H2, resistance k = 100 | 0.10 | 0.00 at n = 500, resolved at n = 1,000 |
| Concentration: death / birth of the main H1 bar at d = 50 | births grow faster than deaths (sec. 4) | 1.15, below the 1.25 threshold (276 without noise) |

The paper reproduces: Rips drops at the same noise to one grid step, spectral distances stay ≥ 0.88 at every dimension from 2 to 50. The gaps are explained (eigenmaps by the Laplacian normalisation, the torus by density) except the sphere H2 with resistance, still open. Where the choices come from: diffusion cuts the noise plateau of the spectrum (at σ = 0.25 the circle pair (μ2, μ3) carries 0.99 / 1.00 of the squared weight for diffusion with t = 8, at k = 15 / 100, against 0.26 / 0.55 for the corrected resistance); the naive resistance scores 0 even without noise at k = 100 and the correction is what makes it work (1.00 to 0.94 up to σ = 0.25); k and t live in a wide flat zone on the circle (21 and 20 settings of 25 hold at σ = 0.1 and 0.2), but no k × t setting carries both loops of the torus (≤ 0.39).

Sources: CU-1an2tzqx07w (5.4, commits 4fda050 and df3133e), CU-1an2tzqx07y (5.5, commit a7ba09e).

## Extra tests on the JEPA latent

Small JEPA: 4-layer conv encoder, 32-d latent, action-conditioned residual MLP predictor unrolled over 3 steps, 2,000 AdamW steps, 24 log-spaced checkpoints; stop-gradient (sg), VICReg, SVReg and a collapsed variant, seeds 0 and 1 (two pillars: seed 0), 20 runs. At step 2000 the probe R² / geodesic Spearman on the pillar map is 0.825 / 0.331 (sg), 0.997 / 0.310 (VICReg), 1.000 / 0.945 (SVReg), 0.034 / −0.070 (collapsed). Sources: CU-1an2tzqx07z (5.6, commit 24b6a55), CU-1an2tzqx080 (5.7, commit b718373).

- **Sector null (5.8).** Cut a 60° sector around the pillar 12 times; a loop "holds" if s_m ≥ 0.5 and margin ≥ 2 (whole cloud over the longest cut cloud), rule fixed before any measure. On 1,000 uniform points, VICReg and SVReg hold their loops in 6 of 6 clouds with Rips, resistance and diffusion, sg and collapsed in none, and no false loop holds on the U. The corrected resistance has a margin of 10.1 to 17.0, against 2.1 to 5.3 for Rips (on the true positions: 13.5 and 2.1): the spectral advantage is in the margin, not in the verdict. Over the four samplings (uniform and trajectories, n = 500 and 1,000), the resistance holds 22 of 24 clouds, Rips 19 of 24, diffusion 12 of 24; along trajectories alone (uneven density), 11 of 12, 7 of 12 and 0 of 12. Source: CU-1an2tzqx081 (5.8, commit d516bd0).
- **PRH (5.9).** On the positive-pair graph of held-out transitions, the mean CCA between the latent and Φ_k is 0.998 at k = 2 for VICReg and SVReg, but at most 0.86 to 0.87 at k = 32. The latent's topology is that of Φ_2 (Rips on Φ_2: 0.92 pillar, 0.93 two pillars), not Φ_32 (0.12, 0.05). Source: CU-1an2tzqx082 (5.9, commits 8e5fc68 and e789eae).
- **Ren's geometry (5.10).** Over 12 runs with a loop, s_m is linked to jaggedness (Spearman −0.95, bootstrap 95 % [−1.00; −0.75]) and to Ren's ρ (+0.89). VICReg holds its loop (s_1 0.90, margin 10.1) with a global ρ of only 0.33 and a folded PCA: the topological score sees what the global ρ misses. Source: CU-1an2tzqx083 (5.10, commit 0242f7b).
- **2D projections (5.11).** Same null on both sides, latent and 2D map. Of the loops that hold in the latent, UMAP keeps 16 and loses 2, t-SNE keeps 16 and loses 2, PCA keeps 3 and loses 3 (the folded VICReg ring). No created loop passes the null. Mean distortions do not see these losses: trustworthiness ≥ 0.998 and continuity 0.992 to 0.999 on the UMAP and t-SNE maps that lost the loop; a CheckViz-style map shows the tear as missing neighbours. Source: CU-1an2tzqx084 (5.11, commit f5a017b, merged as 0674e15).
- **Training (5.12).** On 6 runs, position comes first (steps 10 to 38); the resistance dates the loop at steps 38 to 142, with the geometry for SVReg, while VICReg holds its loop without ever holding its global geometry; Rips dates it later (198 to 1033). No false loop holds on the U at any checkpoint. Source: CU-1an2tzqx085 (5.12, commit 90b4040).

## Conclusion and contribution

| Question | Answer |
|---|---|
| Does the paper reproduce? | Yes: Rips drops to one grid step, spectral ≥ 0.88 at every dimension, gaps explained except sphere H2 with resistance. |
| Where do its choices come from? | The spectrum: diffusion cuts the noise plateau, the correction removes the degree term, k and t live in a wide flat zone. |
| Does the latent carry the maze's topology? | Yes for VICReg and SVReg (1 / 0 / 2 loops, no false one on the U), not for sg and collapsed. |
| Does spectral beat Rips on the latent? | Not in verdict on uniform points; it wins in margin (2.3 to 7.7 times), in constancy (22/24 against 19/24) and in dating the loop. |
| What does it add to Ren et al.? | It counts holes: VICReg keeps its loop with a global ρ of 0.33. |
| Does the loop survive 2D projection? | UMAP 16 of 18, t-SNE 16 of 18, PCA 3 of 6; no false loop passes the null; trustworthiness and continuity miss the losses. |
| When does the loop appear? | After position, with geometry: steps 38 to 142. |

What this brings: a reusable protocol (corrected resistance with k = 15 and no tuning, uniform points, sector null, a map without a hole as a witness, thresholds fixed before measuring); a measured link to PRH (the latent's topology is that of the bottom of the spectrum); a topological score next to Ren's ρ and J; and, for projections, the same method on both sides to say whether a loop seen on a UMAP is kept, lost or created.

## Limits

Two seeds per configuration, one for two pillars: 20 runs, and the correlations of 5.10 are carried by the gap between regularizers. Log-spaced checkpoints date an appearance only to an interval. Points taken along trajectories degrade every score, even on the truth (resistance s_1 0.54): the main verdicts rest on uniform points, which a real robot does not have. No k × t setting carries both loops of the torus, and no toric maze was tested on the JEPA. Sphere H2 with resistance (0.00 against 0.75) is the only gap to the paper left unexplained. Not done: UMAP in higher dimension, DTM and Fermat on the benchmark, Slow SVReg on the JEPA.
