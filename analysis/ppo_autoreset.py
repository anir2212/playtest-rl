"""One scored run of evidence/ppo_autoreset_protocol.json; refuses to overwrite it."""
from __future__ import annotations

import json
from pathlib import Path

from agents import ppo_reset_fix as ppo
from analysis.aggregate import mean_ci

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "evidence/ppo_autoreset_protocol.json"
RESULTS = ROOT / "evidence/ppo_autoreset_results.json"


def main() -> None:
    if RESULTS.exists():
        raise SystemExit(f"{RESULTS.name} exists; the protocol allows one scored run")
    protocol = json.loads(PROTOCOL.read_text())
    rows = []
    for arm, settings in protocol["arms"].items():
        for seed in protocol["seeds"]:
            model, _ = ppo.train(seed, steps=protocol["steps"], **settings)
            rows.append({"arm": arm, "seed": seed, "eval": ppo.evaluate(
                model, seed=1000 + seed, episodes=protocol["evaluation"]["episodes"])})
    by_arm = {arm: {row["seed"]: row["eval"] for row in rows if row["arm"] == arm}
              for arm in protocol["arms"]}
    saved = {row["seed"]: row["eval"]
             for row in json.loads((ROOT / "evidence/neural.json").read_text())["rows"]
             if row["agent"] == "scratch_ppo"}
    differences = {metric: mean_ci([by_arm["corrected"][seed][metric] -
                                    by_arm["historical"][seed][metric]
                                    for seed in protocol["seeds"]])
                   for metric in protocol["metrics"]}
    RESULTS.write_text(json.dumps({
        "rows": rows, "paired_corrected_minus_historical": differences,
        "arm_means": {arm: {metric: mean_ci([values[seed][metric] for seed in protocol["seeds"]])
                            for metric in protocol["metrics"]}
                      for arm, values in by_arm.items()},
        "historical_reproduces_neural_json": by_arm["historical"] == saved}, indent=2) + "\n")
    print(RESULTS.read_text())


if __name__ == "__main__":
    main()
