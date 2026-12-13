"""Check the shipped schedules, checkpoint metadata and measurement denominators."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_alphazero.models import load_model


def read(path):
    return json.loads(path.read_text())


def check_match(match):
    keys = ("wins", "draws", "losses")
    for key in keys:
        assert sum(s[key] for s in match["by_seat"].values()) == match[key]
    assert all(sum(s.values()) == match["games"] // 2 for s in match["by_seat"].values())
    assert (match["wins"] + match["draws"] / 2) / match["games"] == match["score"]


def main():
    for name, meta in read(ROOT / "checkpoints/manifest.json").items():
        data = (ROOT / "checkpoints" / name).read_bytes()
        assert len(data) == meta["bytes"] and hashlib.sha256(data).hexdigest() == meta["sha256"]
    n_models = n_runs = n_matches = n_decisions = 0
    for path in sorted((ROOT / "configs").glob("study_*.json")):
        plan = read(path)
        game = read(path.with_name(plan["training_config"]))["game"]
        for variant in plan["variants"]:
            for seed in plan["seeds"]:
                folder = ROOT / "evidence" / game / variant / f"seed-{seed}"
                run, evaluation = read(folder / "training.json"), read(folder / "evaluation.json")
                assert evaluation["plan"] == plan and evaluation["training_seed"] == seed
                steps = plan["milestones"] if variant == "standard" else [0, plan["milestones"][-1]]
                assert run["milestones"] == steps
                config, history = run["config"], run["history"]
                assert config["seed"] == seed and len(history) == steps[-1]
                assert sum(r["positions"] for r in history) == history[-1]["total_positions"]
                assert history[-1]["updates"] == steps[-1] * config["steps_per_iteration"]
                for step in steps:
                    g, _, meta = load_model(folder / f"model-{step:03d}.pt")
                    assert g.name == game and meta["iterations"] == step and meta["config"] == config
                    n_models += 1
                expected = []
                for step in steps:
                    budgets = plan["budgets"] if step in (0, steps[-1]) else plan["intermediate_budgets"]
                    if variant != "standard":
                        budgets = [] if step == 0 else [0, max(budgets)]
                    expected.extend((step, b) for b in budgets)
                assert [(r["iteration"], r["simulations"]) for r in evaluation["rows"]] == expected
                for row in evaluation["rows"]:
                    assert set(row["matches"]) == set(plan["opponents"])
                    for m in row["matches"].values():
                        check_match(m)
                        assert m["games"] == plan["evaluation_games"] and m["seed"] == plan["match_seed"]
                        n_matches += m["games"]
                    if game == "tictactoe":
                        diag = row["positions"]
                        assert diag["seed"] == plan["position_seed"]
                        overall = diag["overall"]
                        assert overall["positions"] == 4520
                        assert sum(overall[k] for k in ("optimal", "win_to_draw", "win_to_loss", "draw_to_loss")) == 4520
                        for strata in diag["by"].values():
                            assert sum(group["positions"] for group in strata.values()) == 4520
                        n_decisions += 4520
                n_runs += 1
    openings = sorted((ROOT / "evidence/othello6/openings").glob("seed-*.json"))
    assert len(openings) == 6
    for path in openings:
        m = read(path)
        check_match(m)
        assert len(m["opening_pairs"]) * 2 == m["games"]
        assert sum(p["first"] + p["second"] for p in m["opening_pairs"]) == m["wins"] - m["losses"]
    print(f"{n_runs} training runs, {n_models} inference checkpoints, {n_matches} standard-opening games, "
          f"{n_decisions} graded study decisions, {sum(read(p)['games'] for p in openings)} paired-opening games")


if __name__ == "__main__":
    main()
