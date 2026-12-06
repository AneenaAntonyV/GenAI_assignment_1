import json
import re
import shutil
import sys
from pathlib import Path
from datetime import datetime, timezone

import torch
import transformers
import accelerate
from model import create_model


BASE_DIR = Path(__file__).resolve().parent

PAIRS = ["pair1", "pair2", "pair3"]
STRATEGIES = ["zero_shot", "structured"]

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information"
]


def read_text(path):
    text = path.read_text(encoding="utf-8").strip()

    if not text or "REPLACE_WITH_" in text:
        raise ValueError(f"Incomplete file: {path}")

    return text


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )


def build_prompt(pair, strategy):
    paper_a = read_text(
        BASE_DIR / "inputs" / f"{pair}_a.txt"
    )

    paper_b = read_text(
        BASE_DIR / "inputs" / f"{pair}_b.txt"
    )

    template = read_text(
        BASE_DIR / "prompts" / f"{strategy}.txt"
    )

    return template.replace(
        "{paper_a}", paper_a
    ).replace(
        "{paper_b}", paper_b
    )


def parse_response(answer):
    answer = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        answer.strip(),
        flags=re.IGNORECASE
    )

    result = json.loads(answer)

    required = {
        "conflicting_claim",
        "conflict_type",
        "explanation"
    }

    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")

    if set(result) != required:
        raise ValueError("Invalid JSON fields")

    if any(
        not isinstance(value, str) or not value.strip()
        for value in result.values()
    ):
        raise ValueError("Invalid or empty JSON value")

    if result["conflict_type"] not in CONFLICT_TYPES:
        raise ValueError("Invalid conflict category")

    return result


def main():
    config = json.loads(
        read_text(BASE_DIR / "config.json")
    )

    # Check gold labels and input files before inference.
    for pair in PAIRS:
        gold = json.loads(
            read_text(
                BASE_DIR / "gold_labels" / f"{pair}.json"
            )
        )

        if gold["conflict_type"] not in CONFLICT_TYPES:
            raise ValueError(f"Invalid gold label: {pair}")

        for strategy in STRATEGIES:
            build_prompt(pair, strategy)

    # Create a separate folder for every experiment run.
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = BASE_DIR / "outputs" / run_id
    output_dir.mkdir(parents=True)

    # Preserve inputs and source code for reproducibility.
    snapshot = output_dir / "snapshot"
    snapshot.mkdir()

    for folder in ["inputs", "gold_labels", "prompts"]:
        shutil.copytree(
            BASE_DIR / folder,
            snapshot / folder
        )

    for filename in [
        "config.json",
        "model.py",
        "main.py",
        "requirements.txt"
    ]:
        shutil.copy2(
            BASE_DIR / filename,
            snapshot / filename
        )

    # Load the selected language model.
    llm = create_model(config)

    # Save model and environment settings.
    save_json(output_dir / "settings.json", {
        "configuration": config,
        "model_revision": llm.revision,
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "precision": str(llm.model.dtype)
    })

    log = []

    # Run both prompting strategies for all three pairs.
    for pair in PAIRS:
        for strategy in STRATEGIES:

            name = f"{pair}_{strategy}"
            print(f"\nRunning: {name}")

            try:
                prompt = build_prompt(pair, strategy)

                # Save the exact prompt.
                (output_dir / f"{name}_prompt.txt").write_text(
                    prompt,
                    encoding="utf-8"
                )

                # Generate the model response.
                answer = llm.generate(prompt)

                # Save the original model response.
                (output_dir / f"{name}_raw.txt").write_text(
                    answer,
                    encoding="utf-8"
                )

                # Validate and save the JSON prediction.
                result = parse_response(answer)

                save_json(
                    output_dir / f"{name}.json",
                    result
                )

                print(json.dumps(result, indent=4))

                log.append({
                    "experiment": name,
                    "status": "success"
                })

            except Exception as error:
                print("Error:", error)

                log.append({
                    "experiment": name,
                    "status": "failed",
                    "error": str(error)
                })

            save_json(
                output_dir / "experiment_log.json",
                log
            )

    successful = sum(
        item["status"] == "success"
        for item in log
    )

    print(f"\nSuccessful experiments: {successful}/6")
    print("Results saved in:", output_dir)


if __name__ == "__main__":
    main()
