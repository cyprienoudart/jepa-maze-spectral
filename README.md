# jepa-maze-spectral

Finding the loop of a maze in the noisy, high-dimensional latent space of a small JEPA world model, with spectral persistent homology.

> **This repository is an independent re-work / reproduction of Damrich, Berens, Kobak, *Persistent Homology for High-dimensional Data Based on Spectral Methods* (and of Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*; Ren et al., *The Content-Geometry Tradeoff in World Models*; Rieck and Leitte; Nonato and Aupetit; Lespinats and Aupetit, *CheckViz*; Jeon et al., *ZADU*).** It is not affiliated with the authors of these papers. The final deck, a text summary of it and the papers whose license allows redistribution are in [`presentation/`](presentation/).
>
> - Sebastian Damrich, Philipp Berens, Dmitry Kobak. *Persistent Homology for High-dimensional Data Based on Spectral Methods*. NeurIPS 2024. arXiv:2311.03087. <https://arxiv.org/abs/2311.03087>
> - Randall Balestriero, Yann LeCun. *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. arXiv:2610.39302, 2026. <https://arxiv.org/abs/2610.39302>
> - Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, Yann LeCun. *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*. arXiv:2611.35007, 2026. <https://arxiv.org/abs/2611.35007>
> - Bastian Rieck, Heike Leitte. *Persistent Homology for the Evaluation of Dimensionality Reduction Schemes*. Computer Graphics Forum 34(3), 431–440, 2015. <https://doi.org/10.1111/cgf.12655>
> - Luis Gustavo Nonato, Michaël Aupetit. *Multidimensional Projection for Visual Analytics: Linking Techniques with Distortions, Tasks, and Layout Enrichment*. IEEE TVCG 25(8), 2650–2673, 2019. <https://doi.org/10.1109/TVCG.2018.2846735>
> - Sylvain Lespinats, Michaël Aupetit. *CheckViz: Sanity Check and Topological Clues for Linear and Non-Linear Mappings*. Computer Graphics Forum 30(1), 113–125, 2011. <https://doi.org/10.1111/j.1467-8659.2010.01835.x>
> - Hyeon Jeon, Aeri Cho, Jinhwa Jang, Soohyun Lee, Jake Hyun, Hyung-Kwon Ko, Jaemin Jo, Jinwook Seo. *ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings*. IEEE VIS 2023. arXiv:2308.00282. <https://arxiv.org/abs/2308.00282>

## Question

A small action-conditioned JEPA learns a top-down maze. In the **pillar maze** the free space has one loop; the **U maze** has none and is the negative control of every measure.

1. Does persistent homology on **spectral distances** (diffusion distance, effective resistance on a k-nearest-neighbour graph) recover the loop reliably in the JEPA latent, where a plain Rips filtration fails and where a hand sweep of k was needed so far?
2. Does that topology survive the 2D projections people look at (PCA, UMAP, t-SNE)? Is a loop seen on a UMAP really in the latent, and the other way round?

## Main paper

- Sebastian Damrich, Philipp Berens, Dmitry Kobak. *Persistent Homology for High-dimensional Data Based on Spectral Methods*. NeurIPS 2024. arXiv:2311.03087. <https://arxiv.org/abs/2311.03087>, [code](https://github.com/berenslab/eff-ph) (MIT).

Traditional persistent homology becomes very sensitive to noise when data of low intrinsic dimension lives in a high-dimensional ambient space. Spectral distances on the kNN graph, such as diffusion distance and effective resistance, keep detecting the correct topology under high-dimensional noise.

## Related work

- Randall Balestriero, Yann LeCun. *Proving and Improving the Platonic Representation Hypothesis with JEPAs*. arXiv:2610.39302, [code](https://github.com/galilai-group/prh-proof): the optimum of a JEPA is a spectral embedding of the graph of positive pairs.
- Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, Yann LeCun. *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*. arXiv:2611.35007: latent maps of JEPA world models, judged on a PCA, geodesic Spearman and jaggedness per regularizer.
- Bastian Rieck, Heike Leitte. *Persistent Homology for the Evaluation of Dimensionality Reduction Schemes*. Computer Graphics Forum, 2015.
- Luis Gustavo Nonato, Michaël Aupetit. *Multidimensional Projection for Visual Analytics: Linking Techniques with Distortions, Tasks, and Layout Enrichment*. IEEE TVCG, 2019.
- Sylvain Lespinats, Michaël Aupetit. *CheckViz: Sanity Check and Topological Clues for Linear and Non-Linear Mappings*. Computer Graphics Forum, 2011.
- Hyeon Jeon et al. *ZADU: A Python Library for Evaluating the Reliability of Dimensionality Reduction Embeddings*. IEEE VIS, 2023.

## Approach

- Reproduce the paper at small scale: reference shapes (circle, torus, sphere…) embedded in high dimension with Gaussian noise; Rips against diffusion distance and effective resistance; detection scores as noise grows.
- Train a small JEPA on the pillar and U mazes with several regularizers (stop-gradient, VICReg, SVReg, a collapsed variant).
- Compute spectral persistence of the latent and compare it with Rips, with a k sweep, and with a null model that cuts the ring.
- Relate the result to the spectral embedding of positive pairs, and to the geometry measures of Ren et al.
- Measure topological fidelity and distortions of 2D projections of the latent.

CPU or Apple MPS, one heavy computation at a time.

## Setup

Python and dependencies are managed by [uv](https://docs.astral.sh/uv/) (Python version in `.python-version`).

```bash
uv sync
uv run pytest -q
```

Heavy data (trajectories, checkpoints, embeddings, figures) never goes into git. It lives in the directory named by an environment variable:

```bash
export JEPA_MAZE_SPECTRAL_DATA=~/data/jepa-maze-spectral
```

Commands, in the order of the tasks that produced the results (each writes under `$JEPA_MAZE_SPECTRAL_DATA`):

```bash
uv run python scripts/benchmark.py circle                 # noisy circle in R^50, Rips against spectral (Fig. 1)
uv run python scripts/benchmark.py grid --workers 3       # synthetic benchmark over shapes and noise (Fig. 6, 7)
uv run python scripts/benchmark.py dimensions --workers 3 # ambient dimension sweep (Fig. 8)
uv run python scripts/benchmark.py report
uv run python scripts/choices.py all --workers 3          # spectrum, k and t, correction, distance concentration
uv run python scripts/choices.py voids --workers 3        # sphere and torus voids at higher density
uv run python scripts/choices.py report
uv run python scripts/collect.py                          # maze trajectories and uniform points
uv run python scripts/train.py --maps pillar u --seeds 0 1 --steps 2000
uv run python scripts/train.py --maps two_pillars --seeds 0 --steps 2000
uv run python scripts/latent.py run --workers 4           # spectral persistence of the latent, sector null
uv run python scripts/prh.py                              # latent against the spectral embedding of positive pairs
uv run python scripts/geometry.py                         # topology against Ren et al. geometry
uv run python scripts/project.py run --workers 4          # topological fidelity of PCA, UMAP and t-SNE
uv run python scripts/track.py run --workers 4            # spectral persistence along training
```

## How work happens here

One task per branch, worktree and pull request into `main`. Each commit and PR title carries its task id (`spec: … (CU-<id>)`). `main` is protected: squash merge only, the `checks` CI job must pass (`bash tools/ci/checks.sh` runs the same checks locally). Task tracking lives outside the repository.

## Layout

- `src/jepa_maze_spectral/`: the Python package
- `scripts/`: entry points
- `tests/`: tests (`uv run pytest`)
- `tools/`: CI, git and task-tracking helpers
