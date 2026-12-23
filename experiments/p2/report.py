"""Output validation/test score tables and paired operating-day differences."""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser()
parser.add_argument(
    "root", type=Path, nargs="?", default=Path(__file__).resolve().parents[2] / "results"
)
parser.add_argument("--model", type=Path)
parser.add_argument("--test", action="store_true")
args = parser.parse_args()
if args.model:
    from model_runtime import directory, identify

    model = args.model.resolve(strict=True)
    args.root = args.root / directory(model, identify(model)[1])
prefix = "test_" if args.test else ""
results = {}
table = []
groups = ["normal", "grid", "language", "combined"] if args.test else ["normal", "grid"]
for path in sorted(args.root.glob("*/*/metrics.json")):
    seed = path.parents[1].name
    name = path.parent.name
    if not seed.isdecimal() or name.startswith("test_") != args.test:
        continue
    name = name.removeprefix("test_")
    r = json.loads(path.read_bytes())
    results.setdefault(name, {})[seed] = r
    for group in groups:
        data = r if group == "normal" else r[group]
        for key in ["all", "critical", "random"]:
            table.append(
                dict(
                    seed=seed,
                    method=name,
                    condition=group,
                    subset=key,
                    **data[key],
                    pair_accuracy=data["paired_decision_accuracy"] if key == "critical" else None,
                    single_authorized=r.get("single", {}).get("authorized"),
                    single_unauthorized=r.get("single", {}).get("unauthorized"),
                    **r["training_budget"],
                )
            )
if not table:
    parser.error("No results for selected split")
with (args.root / (prefix + "summary.csv")).open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
comparisons = {}
contrasts = [("reroll", name) for name in results if name != "reroll"]
contrasts.extend(("sft", n) for n in ("history", "lookup", "sft_original") if n in results)
if "grid_raw" in results:
    contrasts.append(("grid_safe", "grid_raw"))
for target, name in contrasts:
    records = results[name]
    seeds = sorted(set(records) & set(results.get(target, {})))
    if not seeds:
        continue
    days = list(records[seeds[0]]["by_window"])
    for group, subset in [(g, s) for g in groups for s in ("by_window", "random_by_window")]:

        def loss(r, d, group=group, subset=subset):
            return (r if group == "normal" else r[group])[subset][d]["mean_loss"]

        diff = [
            mean(loss(results[target][s], d) - loss(records[s], d) for s in seeds) for d in days
        ]
        rng = random.Random(701)
        boot = sorted(mean(rng.choices(diff, k=len(diff))) for _ in range(5000))
        comparisons[f"{group}/{subset}/{target}-minus-{name}"] = dict(
            seeds=seeds,
            windows=days,
            diff=diff,
            average=mean(diff),
            descriptive_interval=[boot[125], boot[4874]],
        )
(args.root / (prefix + "paired.json")).write_text(json.dumps(comparisons, indent=2))
