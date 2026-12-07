import json
import re
import shutil
import sys
import time

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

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

    # Check that both paper placeholders exist.
    if "{paper_a}" not in template:
        raise ValueError(
            f"Missing paper_a placeholder in {strategy}.txt"
        )

    if "{paper_b}" not in template:
        raise ValueError(
            f"Missing paper_b placeholder in {strategy}.txt"
        )

    prompt = template.replace(
        "{paper_a}", paper_a
    ).replace(
        "{paper_b}", paper_b
    )

    # Verify both papers are included.
    if paper_a not in prompt or paper_b not in prompt:
        raise ValueError(
            f"Paper text missing in {pair}_{strategy}"
        )

    return prompt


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
        raise ValueError(
            f"Invalid JSON fields. Received: {list(result.keys())}"
        )

    if any(
        not isinstance(value, str) or not value.strip()
        for value in result.values()
    ):
        raise ValueError("Invalid or empty JSON value")

    if result["conflict_type"] not in CONFLICT_TYPES:
        raise ValueError(
            f"Invalid conflict category: {result['conflict_type']}"
        )

    return result


def main():

    config = json.loads(
        read_text(BASE_DIR / "config.json")
    )

    # Validate gold labels and input files.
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

    print("All gold labels and prompts validated.")

    # Create a unique experiment folder.
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = BASE_DIR / "outputs" / run_id
    output_dir.mkdir(parents=True)

    # Preserve the experiment inputs and code.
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

    # Connect to the language model API.
    llm = create_model(config)

    # Save experiment settings without the API key.
    save_json(output_dir / "settings.json", {
        "configuration": config,
        "provider": "Groq",
        "execution_environment": "Local Python using API",
        "python_version": sys.version,
        "groq_version": version("groq"),
        "dotenv_version": version("python-dotenv"),
        "input_type": "abstracts",
        "run_id": run_id
    })

    log = []

    # Execute both strategies for all three pairs.
    for pair in PAIRS:

        for strategy in STRATEGIES:

            name = f"{pair}_{strategy}"

            print(f"\nRunning: {name}")

            try:

                prompt = build_prompt(pair, strategy)

                (output_dir / f"{name}_prompt.txt").write_text(
                    prompt,
                    encoding="utf-8"
                )

                answer = llm.generate(prompt)

                (output_dir / f"{name}_raw.txt").write_text(
                    answer,
                    encoding="utf-8"
                )

                result = parse_response(answer)

                save_json(
                    output_dir / f"{name}.json",
                    result
                )

                print(
                    json.dumps(
                        result,
                        indent=4,
                        ensure_ascii=False
                    )
                )

                log.append({
                    "experiment": name,
                    "status": "success"
                })

            except Exception as error:

                # Show detailed validation errors without
                # exposing sensitive API request information.
                if isinstance(error, ValueError):
                    error_message = str(error)
                else:
                    error_message = type(error).__name__

                print("Error:", error_message)

                log.append({
                    "experiment": name,
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": error_message
                })

            save_json(
                output_dir / "experiment_log.json",
                log
            )

            # Brief pause between API requests.
            time.sleep(2)

    successful = sum(
        item["status"] == "success" for item in log
    )

    print(f"\nSuccessful experiments: {successful}/6")
    print("Results saved in:", output_dir)


if __name__ == "__main__":
    main()
