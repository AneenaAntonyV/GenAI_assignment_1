# Detecting Scientific Conflicts with Prompting

Engineering with Generative AI - WS 2026/27
Assignment 1
Author: Renu Sathvika Nallaparaju

## Objective

This project compares zero-shot and structured prompting
strategies for identifying scientific disagreements
between three pairs of research papers.

## Model

- Model: openai/gpt-oss-20b
- API provider: Groq
- Temperature: 0
- Maximum completion tokens: 1024
- Reasoning effort: low

## Project Structure

- papers/: Research paper PDFs
- inputs/: Paper abstracts
- gold_labels/: Reference answers
- prompts/: Prompt templates
- outputs/: Predictions and evaluation results
- config.json: Model configuration
- model.py: Model interface
- main.py: Experiment execution
- requirements.txt: Dependencies

## Installation

Install the required dependencies:

    python -m pip install -r requirements.txt

Obtain an API key from https://console.groq.com/keys.

Create a .env file in the project directory:

    GROQ_API_KEY=YOUR_API_KEY

The API key must not be committed to Git.

## Execution

Run:

    python main.py

The program executes both prompting strategies on
all three paper pairs and saves the results in a
timestamped folder inside outputs/.

## Model Adaptability

Compatible Groq models can be selected by changing
the model name and generation settings in config.json.

## Evaluation

The predictions are manually compared against the
gold labels based on conflict type correctness,
claim correctness and explanation quality (1-5).

The evaluation results are stored in evaluation.csv.

## Results

| Metric | Zero-shot | Structured |
|---|---:|---:|
| Valid JSON outputs | 3/3 | 3/3 |
| Conflict type accuracy | 66.67% | 0% |
| Claim accuracy | 100% | 100% |
| Mean explanation score | 4.00 | 3.67 |

## Reproducibility

Each run saves the configuration, prompts, raw
responses, predictions and source-code snapshots.

Results may vary between API executions.

## GitHub Repository
https://github.com/AneenaAntonyV/GenAI_assignment_1.git