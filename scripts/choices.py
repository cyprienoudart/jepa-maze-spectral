import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark import load, run_cells

from jepa_maze_spectral import data_dir
from jepa_maze_spectral.benchmark import diffusion as benchmark_diffusion
from jepa_maze_spectral.benchmark import resistance as benchmark_resistance
from jepa_maze_spectral.benchmark import summarize
from jepa_maze_spectral.choices import (
    CONCENTRATION_DIMS,
    EIGENMAP_DIMS,
    KS,
    NOISE_GRID,
    NORMALIZATIONS,
    POINTS,
    RESISTANCE_KS,
    SEEDS,
    SENSITIVITY_NOISE,
    SENSITIVITY_SHAPES,
    SPECTRUM_KS,
    SPECTRUM_NOISE,
    TS,
    VOID_DISTANCES,
    VOID_NOISE,
    WEIGHTINGS,
    concentration_cell,
    coordinate_weights,
    eigenmap_cell,
    holding_settings,
    persistence_ratio,
    resistance_cell,
    sensitivity_cell,
    spectrum_cell,
    void_cell,
    weighting_label,
)

COLORS = {
    "euclidean": "black",
    "pca": "tab:gray",
    "naive_resistance": "tab:orange",
    "corrected_resistance": "tab:pink",
    "corrected_resistance_root": "tab:red",
    "diffusion": "tab:blue",
}


def results_root(n: int) -> Path:
    return data_dir() / "choices" / "5.5" / f"n{n}"


def figures_root() -> Path:
    return data_dir() / "figures" / "5.5"


def save(fig, name: str) -> None:
    target = figures_root() / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)


def spectrum(args) -> None:
    root = results_root(args.n) / "spectrum"
    jobs = [
        (
            root / f"k{k}_sigma{sigma:.4f}_seed{seed}.json",
            spectrum_cell,
            (k, sigma, seed, args.n),
        )
        for k in SPECTRUM_KS
        for sigma in SPECTRUM_NOISE
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def resistance(args) -> None:
    root = results_root(args.n) / "resistance"
    jobs = [
        (root / f"sigma{sigma:.4f}_seed{seed}.json", resistance_cell, (sigma, seed, args.n))
        for sigma in NOISE_GRID
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def sensitivity(args) -> None:
    root = results_root(args.n) / "sensitivity"
    jobs = [
        (
            root / f"{shape}_sigma{sigma:.4f}_seed{seed}.json",
            sensitivity_cell,
            (shape, sigma, seed, args.n),
        )
        for shape in SENSITIVITY_SHAPES
        for sigma in SENSITIVITY_NOISE
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def concentration(args) -> None:
    root = results_root(args.n) / "concentration"
    jobs = [
        (
            root / f"d{dim}_sigma{sigma:.4f}_seed{seed}.json",
            concentration_cell,
            (dim, sigma, seed, args.n),
        )
        for dim in CONCENTRATION_DIMS
        for sigma in NOISE_GRID
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def eigenmaps(args) -> None:
    root = results_root(args.n) / "eigenmaps"
    jobs = [
        (root / f"d{dim}_seed{seed}.json", eigenmap_cell, (dim, seed, args.n))
        for dim in EIGENMAP_DIMS
        for seed in args.seeds
    ]
    run_cells(jobs, args.workers)


def voids(args) -> None:
    root = results_root(args.n) / "voids"
    jobs = [
        (
            root / f"{shape}_sigma{sigma:.4f}_seed{seed}_m{m}.json",
            void_cell,
            (shape, sigma, seed, m, args.n),
        )
        for shape, levels in VOID_NOISE.items()
        for sigma in levels
        for seed in args.seeds
        for m in range(len(VOID_DISTANCES[shape]))
    ]
    run_cells(jobs, args.workers)


def mean_std(values) -> str:
    return f"{np.mean(values):.2f} ± {np.std(values):.2f}"


def spectrum_report(rows: list[dict]) -> list[str]:
    fig, axes = plt.subplots(2, len(SPECTRUM_KS), figsize=(11, 7))
    lines = [
        "",
        "Spectrum of L_sym (circle, seed mean): µ_2, µ_3, µ_4, µ_5 and weight share on µ_2, µ_3",
    ]
    for column, k in enumerate(SPECTRUM_KS):
        for sigma in SPECTRUM_NOISE:
            group = [r for r in rows if r["k"] == k and r["sigma"] == sigma]
            if not group:
                continue
            eigenvalues = np.mean([r["eigenvalues"] for r in group], axis=0)
            axes[0, column].plot(
                np.arange(2, 42), eigenvalues[:40], marker=".", label=f"σ = {sigma:g}"
            )
            shares = {
                label: mean_std([r["shares"][label] for r in group]) for label in group[0]["shares"]
            }
            lines.append(
                f"k={k} σ={sigma:g}: µ2..µ5 = "
                + ", ".join(f"{v:.4f}" for v in eigenvalues[:4])
                + " · shares: "
                + "; ".join(f"{label} {value}" for label, value in shares.items())
            )
            if sigma == max(SPECTRUM_NOISE):
                for family, t in WEIGHTINGS:
                    weights = np.abs(coordinate_weights(eigenvalues, family, t))
                    axes[1, column].semilogy(
                        np.arange(2, 102),
                        (weights / weights[0])[:100],
                        label=weighting_label(family, t),
                        color=COLORS[family],
                        ls="-" if t in (None, 8) else "--",
                    )
        axes[0, column].set_title(f"Circle in R^50, kNN k = {k}: eigenvalues of L_sym")
        axes[0, column].set_xlabel("index i")
        axes[0, column].set_ylabel("µ_i")
        axes[0, column].legend(fontsize=8)
        axes[1, column].set_title(f"Coordinate weights at σ = {max(SPECTRUM_NOISE):g}, normalised")
        axes[1, column].set_xlabel("index i")
        axes[1, column].set_ylim(1e-6, 2)
        axes[1, column].legend(fontsize=8)
    save(fig, "spectrum.png")
    return lines


def resistance_report(rows: list[dict]) -> list[str]:
    curves = summarize(rows, ("family", "k", "method"), "sigma")
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.5))
    for (family, k, label), curve in curves.items():
        axes[0].errorbar(
            curve["x"],
            curve["mean"],
            yerr=curve["std"],
            label=label,
            color=COLORS[family],
            ls="-" if k == 100 else "--",
            marker=".",
            capsize=2,
        )
    axes[0].set_xlabel("noise std σ")
    axes[0].set_ylabel("loop detection score s_1")
    axes[0].set_title("Circle in R^50: naive against corrected resistance")
    axes[0].legend(fontsize=7)
    shown = [
        (family, k)
        for family in ("naive_resistance", "corrected_resistance")
        for k in RESISTANCE_KS
    ]
    for ax, (family, k) in zip(axes[1:], shown, strict=True):
        for row in rows:
            if (row["family"], row["k"], row["seed"]) == (family, k, 0) and np.isclose(
                row["sigma"], 0.25
            ):
                diagram = np.asarray(row["diagram"], dtype=float).reshape(-1, 2)
                ax.scatter(diagram[:, 0], diagram[:, 1], s=6, color=COLORS[family])
        top = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, top], [0, top], color="gray", lw=0.8)
        ax.set_title(f"{family.replace('_', ' ')} k={k}, σ = 0.25, seed 0: H1", fontsize=10)
        ax.set_xlabel("birth")
        ax.set_ylabel("death")
    save(fig, "resistance.png")
    lines = ["", "Circle, s_1 against σ (mean ± std over seeds) and second-bar ratio p2/p1:"]
    lines.append("| method | " + " | ".join(f"σ={s:g}" for s in NOISE_GRID) + " |")
    lines.append("|---|" + "---|" * len(NOISE_GRID))
    for (_, _, label), curve in curves.items():
        cells = []
        for sigma, mean, std in zip(curve["x"], curve["mean"], curve["std"], strict=True):
            ratios = [
                persistence_ratio(r["top_bars"])
                for r in rows
                if r["method"] == label and np.isclose(r["sigma"], sigma)
            ]
            cells.append(f"{mean:.2f} ± {std:.2f} (p2/p1 {np.mean(ratios):.2f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def sensitivity_report(rows: list[dict]) -> list[str]:
    fig, axes = plt.subplots(2 * len(SENSITIVITY_SHAPES), len(SENSITIVITY_NOISE), figsize=(15, 14))
    lines = [
        "",
        "Sensitivity (H1, mean over seeds)",
        "a setting holds when its mean is at least 0.9 × the best spectral mean, itself ≥ 0.3",
    ]
    for row_index, shape in enumerate(SENSITIVITY_SHAPES):
        for column, sigma in enumerate(SENSITIVITY_NOISE):
            group = [r for r in rows if r["shape"] == shape and np.isclose(r["sigma"], sigma)]
            if not group:
                continue
            means = {
                label: float(np.mean([r["score"] for r in group if r["method"] == label]))
                for label in dict.fromkeys(r["method"] for r in group)
            }
            family_of = {r["method"]: r["family"] for r in group}
            spectral = {
                m: v
                for m, v in means.items()
                if family_of[m] in ("diffusion", "corrected_resistance")
            }
            holding = holding_settings(spectral)
            best = max(spectral, key=spectral.get)
            heat = np.array([[means[f"Diffusion k={k}, t={t}"] for t in TS] for k in KS])
            ax = axes[2 * row_index, column]
            image = ax.imshow(heat, vmin=0, vmax=1, cmap="viridis", origin="lower")
            for i in range(len(KS)):
                for j in range(len(TS)):
                    ax.text(
                        j,
                        i,
                        f"{heat[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if heat[i, j] < 0.6 else "black",
                    )
            ax.set_xticks(range(len(TS)), [str(t) for t in TS])
            ax.set_yticks(range(len(KS)), [str(k) for k in KS])
            ax.set_xlabel("diffusion steps t")
            ax.set_ylabel("k")
            ax.set_title(f"{shape}, σ = {sigma:g}: diffusion")
            fig.colorbar(image, ax=ax, fraction=0.046)
            ax = axes[2 * row_index + 1, column]
            resist = [means[f"Corrected resistance k={k}"] for k in KS]
            ax.plot(
                KS,
                resist,
                marker="o",
                color=COLORS["corrected_resistance"],
                label="Corrected resistance",
            )
            ax.axhline(means["Euclidean"], color=COLORS["euclidean"], label="Euclidean")
            for axes_count, style in zip((2, 10, 20), (":", "-.", "--"), strict=True):
                ax.axhline(
                    means[f"PCA {axes_count} + Euclidean"],
                    color=COLORS["pca"],
                    ls=style,
                    label=f"PCA {axes_count} + Euclidean",
                )
            ax.set_xscale("log")
            ax.set_xticks(KS, [str(k) for k in KS])
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("k")
            ax.set_ylabel("detection score")
            ax.set_title(f"{shape}, σ = {sigma:g}: resistance and controls")
            ax.legend(fontsize=7)
            pca = {a: means[f"PCA {a} + Euclidean"] for a in (2, 10, 20)}
            lines.append(
                f"{shape} σ={sigma:g}: best spectral {best} = {spectral[best]:.2f}; "
                f"hold ({len(holding)}/{len(spectral)}): {', '.join(sorted(holding)) or 'none'}; "
                f"Euclidean {means['Euclidean']:.2f}; "
                + ", ".join(
                    f"PCA {a} {v:.2f}{' (as good)' if v >= 0.9 * spectral[best] else ''}"
                    for a, v in pca.items()
                )
                + "; resistance by k: "
                + ", ".join(f"{k}: {v:.2f}" for k, v in zip(KS, resist, strict=True))
            )
            lines.append(
                "  diffusion k×t: "
                + " · ".join(
                    f"k={k}: " + "/".join(f"{heat[i, j]:.2f}" for j in range(len(TS)))
                    for i, k in enumerate(KS)
                )
                + f" (t = {'/'.join(map(str, TS))})"
            )
    save(fig, "sensitivity.png")
    return lines


CONCENTRATION_KEYS = ("concentration", "birth", "death", "predicted_death", "score")


def concentration_means(rows: list[dict], dim: int) -> dict:
    group = [r for r in rows if r["ambient_dim"] == dim]
    sigmas = sorted({r["sigma"] for r in group})
    means = {
        key: np.array([np.nanmean([r[key] for r in group if r["sigma"] == s]) for s in sigmas])
        for key in CONCENTRATION_KEYS
    }
    return {"sigma": np.array(sigmas)} | means


def concentration_report(rows: list[dict]) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    lines = [
        "",
        "Concentration, circle, Euclidean Rips (seed mean): nearest/pairwise distance,",
        "most persistent H1 bar birth and death (predicted death), death/birth, s_1",
    ]
    for dim in CONCENTRATION_DIMS:
        m = concentration_means(rows, dim)
        if not len(m["sigma"]):
            continue
        color = (
            axes[0]
            .plot(m["sigma"], m["concentration"], marker=".", label=f"d = {dim}")[0]
            .get_color()
        )
        axes[1].plot(m["sigma"], m["birth"], marker=".", color=color, label=f"birth, d = {dim}")
        axes[1].plot(m["sigma"], m["death"], marker="^", color=color, label=f"death, d = {dim}")
        axes[1].plot(m["sigma"], m["predicted_death"], ls=":", color=color)
        axes[2].plot(m["sigma"], m["score"], marker=".", color=color, label=f"d = {dim}")
        for i, sigma in enumerate(m["sigma"]):
            lines.append(
                f"d={dim} σ={sigma:g}: nn/pair {m['concentration'][i]:.2f}"
                f" · birth {m['birth'][i]:.3f} · death {m['death'][i]:.3f}"
                f" (pred. {m['predicted_death'][i]:.3f})"
                f" · death/birth {m['death'][i] / m['birth'][i]:.2f} · s1 {m['score'][i]:.2f}"
            )
    axes[0].set_title("Median nearest-neighbour / median pairwise distance")
    axes[1].set_title("Most persistent H1 bar (dotted: predicted death √(3 + 2dσ²))")
    axes[2].set_title("Loop detection score s_1, Euclidean Rips")
    for ax in axes:
        ax.set_xlabel("noise std σ")
        ax.legend(fontsize=7)
    save(fig, "concentration.png")
    return lines


def eigenmap_report(rows: list[dict]) -> list[str]:
    curves = summarize(rows, ("normalization",), "ambient_dim")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (name,), curve in curves.items():
        ax.errorbar(
            curve["x"],
            curve["mean"],
            yerr=curve["std"],
            marker=".",
            capsize=2,
            label=f"eigenmaps, {name}",
        )
    twin = ax.twinx()
    dims = sorted({r["ambient_dim"] for r in rows})
    variation = [
        np.mean([r["degree_variation"] for r in rows if r["ambient_dim"] == d]) for d in dims
    ]
    twin.plot(dims, variation, color="gray", ls=":", label="degree std / mean")
    twin.set_ylabel("kNN degree std / mean")
    ax.set_xlabel("ambient dimension d")
    ax.set_ylabel("loop detection score s_1")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Circle, σ = 0.25, Laplacian eigenmaps k = 15, 2 axes")
    ax.legend(fontsize=8, loc="lower left")
    twin.legend(fontsize=8, loc="lower right")
    save(fig, "eigenmaps.png")
    lines = ["", "Eigenmaps (circle σ = 0.25, k = 15, 2 axes), s_1 against d:"]
    lines.append("| normalization | " + " | ".join(f"d={d}" for d in dims) + " |")
    lines.append("|---|" + "---|" * len(dims))
    for name in NORMALIZATIONS:
        curve = curves.get((name,))
        if curve is not None:
            lines.append(
                f"| {name} | "
                + " | ".join(
                    f"{m:.2f} ± {s:.2f}" for m, s in zip(curve["mean"], curve["std"], strict=True)
                )
                + " |"
            )
    lines.append("| degree std / mean | " + " | ".join(f"{v:.2f}" for v in variation) + " |")
    return lines


def benchmark_label(distance) -> str:
    if distance.family == "corrected_resistance":
        return benchmark_resistance(distance.k).label
    return benchmark_diffusion(distance.k, distance.t).label


def cell_minutes(folder: Path) -> float:
    return sum(json.loads(p.read_text())[0]["seconds"] for p in folder.glob("*.json")) / 60


def benchmark_voids() -> list[dict]:
    folder = data_dir() / "benchmark" / "5.4" / f"n{POINTS}" / "noise_void500"
    return [r for r in load(folder) if r["homology"] == 2 and r["family"] != "euclidean"]


def void_report(rows: list[dict]) -> list[str]:
    earlier = benchmark_voids()
    fig, axes = plt.subplots(1, len(VOID_NOISE), figsize=(11, 4.5))
    lines = ["", "H2 now (5.5) against n = 500 (5.4), mean ± std over seeds:"]
    for ax, shape in zip(axes, VOID_NOISE, strict=True):
        for distance in VOID_DISTANCES[shape]:
            for source, label, style, n in (
                (rows, distance.label, "-", rows[0]["n"]),
                (earlier, benchmark_label(distance), ":", 500),
            ):
                group = [r for r in source if r["shape"] == shape and r["method"] == label]
                sigmas = sorted({r["sigma"] for r in group})
                scores = [[r["score"] for r in group if r["sigma"] == s] for s in sigmas]
                ax.plot(
                    sigmas,
                    [np.mean(v) for v in scores],
                    ls=style,
                    marker=".",
                    color=COLORS[distance.family],
                    label=f"{distance.label}, n = {n}",
                )
                shown = [
                    f"σ={s:g} {mean_std(v)}"
                    for s, v in zip(sigmas, scores, strict=True)
                    if min(VOID_NOISE[shape]) - 0.06 <= s <= max(VOID_NOISE[shape]) + 0.06
                ]
                lines.append(f"{shape} {distance.label} n={n}: " + ", ".join(shown))
        ax.set_title(f"{shape}: void detection score s (H2)")
        ax.set_xlabel("noise std σ")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
    save(fig, "voids.png")
    return lines


def report(args) -> None:
    root = results_root(args.n)
    sections = (
        ("spectrum", spectrum_report),
        ("resistance", resistance_report),
        ("sensitivity", sensitivity_report),
        ("concentration", concentration_report),
        ("eigenmaps", eigenmap_report),
        ("voids", void_report),
    )
    lines = [f"5.5, n = {args.n}, R^50 unless stated"]
    for folder, build in sections:
        rows = load(root / folder)
        if rows:
            lines += build(rows)
            lines.append(f"{folder}: {cell_minutes(root / folder):.1f} min of cell time")
    text = "\n".join(lines)
    target = figures_root() / "table.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n")
    print(text)


COMMANDS = {
    "spectrum": spectrum,
    "resistance": resistance,
    "sensitivity": sensitivity,
    "concentration": concentration,
    "eigenmaps": eigenmaps,
    "voids": voids,
    "report": report,
}


def main():
    parser = argparse.ArgumentParser(description="Where the choices of Damrich et al. come from.")
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("--n", type=int, default=POINTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.command == "all":
        for name in (
            "spectrum",
            "resistance",
            "concentration",
            "eigenmaps",
            "sensitivity",
            "report",
        ):
            COMMANDS[name](args)
    else:
        COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
