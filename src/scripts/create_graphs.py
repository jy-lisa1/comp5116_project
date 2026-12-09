from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def find_project_root() -> Path:
    project_root = next(
        (
            path
            for path in (Path.cwd(), *Path.cwd().parents)
            if (path / "results").is_dir() or (path / "data" / "raw").is_dir()
        ),
        None,
    )
    if project_root is None:
        raise RuntimeError("Could not locate project root.")
    return project_root


JUDGE_DIR = "judge_ablations"
F1_AT5_JUDGE_DIR = "f1@5_matrices"  # judge F1@5 matrices: results/judge_ablations/f1@5_matrices/<run>.csv


def load_judge_results(path: Path) -> dict[str, pd.DataFrame]:
    """Reads a judge ablation file (long format: table, metric, after_batch, eval_batch, value)."""
    df = pd.read_csv(path)
    data = {
        "summary": (
            df[df["table"] == "summary"]
            .pivot(index="after_batch", columns="metric", values="value")
            .reset_index()
        ),
        "per_batch_forgetting": (
            df[df["table"] == "per_batch_forgetting"]
            .pivot(index="eval_batch", columns="metric", values="value")
            .rename_axis(index="batch", columns=None)
            .reset_index()
        ),
    }
    for metric in ["macro_f1", "acc", "macro_prec", "micro_prec"]:
        data[f"{metric}_matrix"] = (
            df[(df["table"] == "matrix") & (df["metric"] == metric)]
            .pivot(index="after_batch", columns="eval_batch", values="value")
        )
    return data


JUDGE_RUN = "judge_merge_learned_seed42"  # the proposed method: merged model, learned trust


def judge_run(results_dir: Path) -> set[str]:
    """The judge run to plot (JUDGE_RUN), or an empty set if its file is missing."""
    if not (results_dir / JUDGE_DIR / f"{JUDGE_RUN}.csv").is_file():
        print(f"Judge run not found: {JUDGE_RUN}")
        return set()
    print(f"Judge run: {JUDGE_RUN}")
    return {JUDGE_RUN}


def load_model_results(results_dir: Path, model_name: str) -> dict[str, pd.DataFrame]:
    """Loads summary, matrices, and per-batch forgetting for a model."""
    model_dir = results_dir / model_name
    combined_file = results_dir / f"{model_name}.csv"
    judge_file = results_dir / JUDGE_DIR / f"{model_name}.csv"

    data = {}
    if judge_file.is_file():
        data = load_judge_results(judge_file)
    elif model_dir.is_dir():
        data["summary"] = pd.read_csv(model_dir / "summary.csv")
        data["macro_f1_matrix"] = pd.read_csv(model_dir / "macro_f1_matrix.csv", index_col=0)
        data["acc_matrix"] = pd.read_csv(model_dir / "acc_matrix.csv", index_col=0)
        data["macro_prec_matrix"] = pd.read_csv(model_dir / "macro_prec_matrix.csv", index_col=0)
        data["micro_prec_matrix"] = pd.read_csv(model_dir / "micro_prec_matrix.csv", index_col=0)
        data["per_batch_forgetting"] = pd.read_csv(model_dir / "per_batch_forgetting.csv")
    elif combined_file.is_file():
        df = pd.read_csv(combined_file)
        data["summary"] = (
            df[df["table"] == "summary"].dropna(axis=1, how="all").drop(columns=["table"])
        )
        data["per_batch_forgetting"] = (
            df[df["table"] == "per_batch_forgetting"]
            .dropna(axis=1, how="all")
            .drop(columns=["table"])
        )
        for mat_name in ["macro_f1_matrix", "acc_matrix", "macro_prec_matrix", "micro_prec_matrix"]:
            mat = (
                df[df["table"] == mat_name]
                .dropna(axis=1, how="all")
                .drop(columns=["table"])
                .set_index("after_batch")
            )
            data[mat_name] = mat
    else:
        raise FileNotFoundError(f"No results found for '{model_name}' in {results_dir}")

    # F1@5 (ranking F1 over each row's top 5 genera): the main metric for the graphs.
    if judge_file.is_file():
        f1_at5_file = results_dir / JUDGE_DIR / F1_AT5_JUDGE_DIR / f"{model_name}.csv"
    else:
        f1_at5_file = model_dir / "f1@5_matrix.csv"
    if not f1_at5_file.is_file():
        raise FileNotFoundError(f"No F1@5 matrix for '{model_name}': {f1_at5_file}")
    data["f1@5_matrix"] = pd.read_csv(f1_at5_file, index_col=0)

    for mat_name in ["macro_f1_matrix", "acc_matrix", "macro_prec_matrix", "micro_prec_matrix", "f1@5_matrix"]:
        data[mat_name].index = data[mat_name].index.astype(int)
        data[mat_name].columns = [int(float(c)) for c in data[mat_name].columns]

    return data


def forgetting_from_matrix(mat: pd.DataFrame) -> pd.DataFrame:
    """Per earlier batch: best score before the final batch minus the final score."""
    final_b = mat.index.max()
    rows = []
    for b in [c for c in mat.columns if c < final_b]:
        best_prior = mat.loc[[r for r in mat.index if b <= r < final_b], b].max()
        rows.append({"batch": b, "forgetting": best_prior - mat.loc[final_b, b]})
    return pd.DataFrame(rows)


def compare_models(results_dir: Path, model_names: list[str]) -> None:
    out_dir = results_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    all_data = {name: load_model_results(results_dir, name) for name in model_names}

    # ------------------------------------------------------------------
    # Sequential Trends Across Batches (Plasticity, Retention, Forgetting)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    metrics = [
        ("avg_seen_f1", "Avg Seen Macro-F1 (Overall Retention)", "Macro-F1"),
        ("batch_f1", "New Batch Macro-F1 (Plasticity)", "Macro-F1"),
        ("avg_seen_micro_prec", "Avg Seen Micro-Precision", "Micro-Precision"),
        ("avg_forgetting_f1", "Avg Forgetting (Lower = Better)", "Forgetting (Macro-F1)"),
    ]

    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        for name in model_names:
            summary = all_data[name]["summary"]
            ax.plot(
                summary["after_batch"],
                summary[col],
                marker="o",
                linewidth=2.2,
                label=name,
            )
        if col == "avg_forgetting_f1":
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("After Training Batch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(summary["after_batch"])
        ax.legend()

    fig.suptitle("Model Comparison Across Sequential Batches", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "sequential_batch_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Final State After Batch 5: Per-Batch F1@5 & Net Forgetting
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: Final F1@5 on every test batch (1..5) after Batch 5
    final_f1_rows = []
    for name in model_names:
        f1_mat = all_data[name]["f1@5_matrix"]
        final_b = f1_mat.index.max()
        for eval_b in f1_mat.columns:
            final_f1_rows.append(
                {
                    "model": name,
                    "test_batch": f"Batch {eval_b}",
                    "final_f1@5": f1_mat.loc[final_b, eval_b],
                }
            )
    final_f1_df = pd.DataFrame(final_f1_rows)
    sns.barplot(data=final_f1_df, x="test_batch", y="final_f1@5", hue="model", ax=axes[0])
    axes[0].set_title("Final F1@5 per Test Batch (After Batch 5)")
    axes[0].set_xlabel("Test Batch")
    axes[0].set_ylabel("F1@5")

    # Panel B: Net Forgetting per Historical Batch (1..4) after Batch 5, from the F1@5 matrix
    forgetting_rows = []
    for name in model_names:
        f_df = forgetting_from_matrix(all_data[name]["f1@5_matrix"])
        f_df["model"] = name
        f_df["test_batch"] = f_df["batch"].apply(lambda b: f"Batch {int(b)}")
        forgetting_rows.append(f_df)
    all_forgetting_df = pd.concat(forgetting_rows, ignore_index=True)

    sns.barplot(data=all_forgetting_df, x="test_batch", y="forgetting", hue="model", ax=axes[1])
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title("Net Forgetting per Historical Batch (Lower = Better)")
    axes[1].set_xlabel("Historical Batch")
    axes[1].set_ylabel("Forgetting (Peak - Final F1@5)")

    fig.suptitle("End-of-Run Performance & Forgetting by Model", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "performance_after_final_batch_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # F1@5 Heatmaps for Each Model
    # ------------------------------------------------------------------
    n = len(model_names)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5), squeeze=False)
    vmin = min(all_data[m]["f1@5_matrix"].min().min() for m in model_names)
    vmax = max(all_data[m]["f1@5_matrix"].max().max() for m in model_names)

    for ax, name in zip(axes[0], model_names):
        sns.heatmap(
            all_data[name]["f1@5_matrix"],
            annot=True,
            fmt=".4f",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Evaluated Test Batch")
        ax.set_ylabel("After Training Batch")

    fig.suptitle("F1@5 Evaluation Matrices (Shared Color Scale)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "f1_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Judge ablations (merged model), in plotting order: file name -> label
JUDGE_ABLATIONS = {
    "judge_merge_new_seed42": "new (no merge, fair baseline)",
    "judge_merge_evidence_seed42": "evidence (counting rule)",
    "judge_merge_learned_seed42": "learned (proposed)",
}


def compare_judge_ablations(results_dir: Path) -> None:
    """Separate F1@5 graphs comparing the judge ablations only.

    Saves to results/comparison/judge_ablations/. All panels come from the F1@5 matrices in
    results/judge_ablations/f1@5_matrices/ (forgetting = best earlier score - current score).
    """
    mat_dir = results_dir / JUDGE_DIR / F1_AT5_JUDGE_DIR
    mats = {}
    for run, label in JUDGE_ABLATIONS.items():
        path = mat_dir / f"{run}.csv"
        if not path.is_file():
            print(f"Judge ablation not found, skipped: {path}")
            continue
        mat = pd.read_csv(path, index_col=0)
        mat.index = mat.index.astype(int)
        mat.columns = [int(float(c)) for c in mat.columns]
        mats[label] = mat
    if not mats:
        return

    out_dir = results_dir / "comparison" / "judge_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    labels = list(mats)

    # 1. Across batches: average over seen batches, newest batch, average forgetting
    rows = []
    for label, mat in mats.items():
        for t in mat.index:
            seen = [b for b in mat.columns if b <= t]
            forgetting = [
                mat.loc[[r for r in mat.index if b <= r < t], b].max() - mat.loc[t, b]
                for b in seen if b < t
            ]
            rows.append({
                "model": label,
                "after_batch": t,
                "avg_seen": mat.loc[t, seen].mean(),
                "newest": mat.loc[t, t],
                "avg_forgetting": float(np.mean(forgetting)) if forgetting else 0.0,
            })
    seq = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    panels = [
        ("avg_seen", "Avg F1@5 over Seen Batches (Overall)", "F1@5"),
        ("newest", "F1@5 on the Newest Batch (Plasticity)", "F1@5"),
        ("avg_forgetting", "Avg Forgetting (Lower = Better)", "Forgetting (F1@5)"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for label in labels:
            part = seq[seq["model"] == label]
            ax.plot(part["after_batch"], part[col], marker="o", linewidth=2.2, label=label)
        if col == "avg_forgetting":
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("After Training Batch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(seq["after_batch"].unique()))
        ax.legend()
    fig.suptitle("Judge Ablations Across Sequential Batches", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "judge_ablations_sequential.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. After the final batch: F1@5 per test batch and forgetting per earlier batch
    final_rows, forgetting_rows = [], []
    for label, mat in mats.items():
        final_b = mat.index.max()
        for b in mat.columns:
            final_rows.append({"model": label, "test_batch": f"Batch {b}", "f1@5": mat.loc[final_b, b]})
        f_df = forgetting_from_matrix(mat)
        f_df["model"] = label
        f_df["test_batch"] = f_df["batch"].apply(lambda b: f"Batch {int(b)}")
        forgetting_rows.append(f_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=pd.DataFrame(final_rows), x="test_batch", y="f1@5", hue="model", ax=axes[0])
    axes[0].set_title("Final F1@5 per Test Batch (After Batch 5)")
    axes[0].set_xlabel("Test Batch")
    axes[0].set_ylabel("F1@5")
    sns.barplot(
        data=pd.concat(forgetting_rows, ignore_index=True),
        x="test_batch", y="forgetting", hue="model", ax=axes[1],
    )
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title("Net Forgetting per Historical Batch (Lower = Better)")
    axes[1].set_xlabel("Historical Batch")
    axes[1].set_ylabel("Forgetting (Peak - Final F1@5)")
    fig.suptitle("Judge Ablations: End-of-Run Performance & Forgetting", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "judge_ablations_final.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. F1@5 heatmaps
    n = len(labels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5), squeeze=False)
    vmin = min(m.min().min() for m in mats.values())
    vmax = max(m.max().max() for m in mats.values())
    for ax, label in zip(axes[0], labels):
        sns.heatmap(
            mats[label], annot=True, fmt=".4f", cmap="YlGnBu", vmin=vmin, vmax=vmax,
            linewidths=0.5, linecolor="white", ax=ax,
        )
        ax.set_title(label)
        ax.set_xlabel("Evaluated Test Batch")
        ax.set_ylabel("After Training Batch")
    fig.suptitle("Judge Ablations: F1@5 Evaluation Matrices (Shared Color Scale)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "judge_ablations_f1_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Judge ablation graphs saved to {out_dir}")


if __name__ == "__main__":
    project_root = find_project_root()
    results_dir = project_root / "results"

    # Automatically finds every model saved in results/
    # Or pass an explicit order, e.g.: ["naive_baseline", "ewc", "lwf", "adaptive"]
    discovered_models = sorted(
        {
            p.name
            for p in results_dir.iterdir()
            if p.is_dir() and (p / "summary.csv").is_file()
        }
        | {
            p.stem
            for p in results_dir.glob("*.csv")
            if p.stem != "model_leaderboard"
        }
        | judge_run(results_dir)
    )

    if not discovered_models:
        raise RuntimeError(f"No saved model results found in {results_dir}")

    compare_models(results_dir, discovered_models)
    compare_judge_ablations(results_dir)