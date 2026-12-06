import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

PAIRS = ["pair1", "pair2", "pair3"]
STRATEGIES = ["zero_shot", "structured"]


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    # Select the experiment run.
    runs = sorted(
        path for path in OUTPUT_DIR.iterdir()
        if path.is_dir()
        and (path / "settings.json").exists()
    )

    if not runs:
        print("No experiment results found.")
        return

    for i, run in enumerate(runs, 1):
        print(f"{i}: {run.name}")

    while True:
        selection = input("Select experiment run: ")

        if selection.isdigit():
            index = int(selection)
            if 1 <= index <= len(runs):
                break

        print("Invalid selection.")

    run_dir = runs[index - 1]

    results = []

    for pair in PAIRS:

        gold = read_json(
            run_dir / "snapshot" /
            "gold_labels" / f"{pair}.json"
        )

        for strategy in STRATEGIES:

            path = run_dir / f"{pair}_{strategy}.json"

            if not path.exists():
                print(f"Missing prediction: {path.name}")
                continue

            prediction = read_json(path)

            print("\n" + "=" * 50)
            print(f"Pair: {pair}")
            print(f"Strategy: {strategy}")

            # Automatically evaluate the conflict type.
            type_correct = (
                gold["conflict_type"]
                == prediction["conflict_type"]
            )

            print("\nGold type:", gold["conflict_type"])
            print("Predicted type:", prediction["conflict_type"])
            print("Type correct:", type_correct)

            # Manually evaluate the conflicting claim.
            print("\nGold claim:", gold["conflicting_claim"])
            print("Predicted claim:", prediction["conflicting_claim"])

            while True:
                answer = input(
                    "Claim correct? (y/n): "
                ).strip().lower()

                if answer in ["y", "n"]:
                    break

            claim_correct = answer == "y"

            # Manually evaluate the explanation.
            print("\nEvidence A:", gold["evidence_a"])
            print("Evidence B:", gold["evidence_b"])
            print("\nGold explanation:", gold["explanation"])
            print("Predicted explanation:", prediction["explanation"])

            while True:
                score = input("Explanation score (1-5): ")

                if score in ["1", "2", "3", "4", "5"]:
                    score = int(score)
                    break

            notes = input("Evaluation notes: ")

            results.append({
                "pair": pair,
                "strategy": strategy,
                "type_correct": type_correct,
                "claim_correct": claim_correct,
                "explanation_score": score,
                "notes": notes
            })

            # Save evaluation progress.
            pd.DataFrame(results).to_csv(
                run_dir / "evaluation.csv",
                index=False
            )

    if not results:
        print("No valid predictions to evaluate.")
        return

    df = pd.DataFrame(results)

    print("\nEvaluation Results:")
    print(df.to_string(index=False))

    # Compare both prompting strategies.
    summary = df.groupby("strategy").agg(
        evaluated_pairs=("pair", "count"),
        type_accuracy=("type_correct", "mean"),
        claim_accuracy=("claim_correct", "mean"),
        mean_explanation_score=("explanation_score", "mean")
    )

    summary["type_accuracy"] *= 100
    summary["claim_accuracy"] *= 100

    summary.to_csv(run_dir / "summary.csv")

    print("\nStrategy Comparison:")
    print(summary.round(2))

    # Identify potential failure cases.
    failures = df[
        (~df["type_correct"]) |
        (~df["claim_correct"]) |
        (df["explanation_score"] < 5)
    ]

    failures.to_csv(
        run_dir / "failure_cases.csv",
        index=False
    )

    print(f"\nEvaluated {len(df)} out of 6 predictions.")
    print("Evaluation completed.")


if __name__ == "__main__":
    main()
