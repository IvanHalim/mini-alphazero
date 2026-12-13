"""Summarize the measured seeds and draw learning curves from saved evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(evaluations):
    groups = defaultdict(list)
    for result in evaluations:
        for row in result["rows"]:
            metrics = {f"{opponent}_score": match["score"] for opponent, match in row["matches"].items()}
            if "positions" in row:
                p = row["positions"]["overall"]
                metrics.update(optimal_fraction=p["optimal_fraction"], network_mae=p["network_value"]["mae"])
                if "search_value" in p:
                    metrics["search_mae"] = p["search_value"]["mae"]
            groups[result["game"], result["variant"], row["iteration"], row["simulations"]].append(
                (result["training_seed"], metrics))
    records = []
    for (game, variant, iteration, budget), runs in sorted(groups.items()):
        runs.sort()
        stats = {}
        for key in runs[0][1]:
            values = [metrics[key] for _, metrics in runs]
            stats[key] = {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None,
                          "min": min(values), "max": max(values)}
        records.append({"game": game, "variant": variant, "iteration": iteration, "simulations": budget,
                        "seeds": [seed for seed, _ in runs], "metrics": stats})
    return records


def summarize_openings(root):
    """Pair pre/post scores on the same opening, keeping both colors together."""
    records = []
    for path in sorted(root.glob("seed-*-000.json")):
        start = json.loads(path.read_text())
        end = json.loads(path.with_name(path.name.replace("-000.json", "-012.json")).read_text())
        first, last = start["opening_pairs"], end["opening_pairs"]
        if [p["moves"] for p in first] != [p["moves"] for p in last]:
            raise ValueError("Paired checkpoints must use the same opening sequence in both seats")
        differences = np.array([(b["first"] + b["second"] - a["first"] - a["second"]) / 4
                                for a, b in zip(first, last)])
        rng = np.random.default_rng(17001)
        means = rng.choice(differences, (10_000, len(differences))).mean(axis=1)
        records.append({"training_seed": start["metadata"]["config"]["seed"], "pairs": len(first),
                        "score_before": start["score"], "score_after": end["score"],
                        "mean_difference": float(differences.mean()),
                        "paired_bootstrap_95pct": np.quantile(means, [.025, .975]).tolist()})
    if records:
        (root / "paired_summary.json").write_text(json.dumps(
            {"resampling_unit": "one opening, both colors and both checkpoints",
             "bootstrap_seed": 17001, "replicates": 10000, "runs": records}, indent=2) + "\n")


def plot(root, game, runs):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.3), layout="constrained")
    search_budget = min(b for b in runs[0][1]["plan"]["budgets"] if b > 0)
    if game == "tictactoe":
        panels = [("Network optimal actions", "Fraction", 0, lambda r: r["positions"]["overall"]["optimal_fraction"]),
                  ("PUCT optimal actions", "Fraction", search_budget, lambda r: r["positions"]["overall"]["optimal_fraction"]),
                  ("Network value vs. exact", "Mean absolute error", 0, lambda r: r["positions"]["overall"]["network_value"]["mae"]),
                  ("Network vs. perfect minimax", "Match score", 0, lambda r: r["matches"]["minimax"]["score"])]
    else:
        panels = [("Network vs. random", "Match score", 0, lambda r: r["matches"]["random"]["score"]),
                  ("PUCT vs. random", "Match score", search_budget, lambda r: r["matches"]["random"]["score"]),
                  ("Network vs. depth-2 minimax", "Match score", 0, lambda r: r["matches"]["minimax"]["score"]),
                  ("PUCT vs. depth-2 minimax", "Match score", search_budget, lambda r: r["matches"]["minimax"]["score"])]
    for seed, result, history in sorted(runs):
        for ax, (title, ylabel, budget, measure) in zip(axes.flat, panels):
            rows = [r for r in result["rows"] if r["simulations"] == budget]
            ax.plot([r["iteration"] for r in rows], [measure(r) for r in rows], "o-", label=f"Seed {seed}")
            ax.set(title=title + (f" ({budget} sims)" if budget else ""), ylabel=ylabel, ylim=(-.03, 1.03))
        for ax, key, title in zip(axes.flat[4:], ("policy_loss", "value_loss"), ("Policy cross entropy", "Value MSE")):
            ax.plot([r["iteration"] for r in history], [r[key] for r in history], label=f"Seed {seed}")
            ax.set(title=title, ylabel="Mean minibatch loss")
    for ax in axes.flat:
        ax.set_xlabel("Training iteration")
        ax.set_xticks(runs[0][1]["plan"]["milestones"])
        ax.grid(alpha=.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Tic-Tac-Toe" if game == "tictactoe" else "6×6 Othello · standard opening", fontsize=15)
    fig.savefig(root / f"{game}_learning.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    paths = sorted(args.input.glob("*/*/seed-*/evaluation.json"))
    if not paths:
        parser.error("The input has no evaluated study runs")
    evaluations = []
    standard = defaultdict(list)
    for path in paths:
        result = json.loads(path.read_text())
        evaluations.append(result)
        if result["variant"] == "standard":
            history = json.loads(path.with_name("training.json").read_text())["history"]
            standard[result["game"]].append((result["training_seed"], result, history))
    for game, runs in standard.items():
        plot(args.input, game, runs)
    summarize_openings(args.input / "othello6" / "openings")
    (args.input / "summary.json").write_text(json.dumps(summarize(evaluations), indent=2) + "\n")
    print(f"Summarized {len(evaluations)} runs.")


if __name__ == "__main__":
    main()
