"""Train the spam classifier on Adaption.

The Enron Spam dataset is imported by Adaption's servers straight from Kaggle.
Nothing is downloaded to this machine.

Usage:
    python train_model.py --show-results   # show data, algorithm and scores of the finished run (free, instant)
    python train_model.py --max-rows 2000  # start a new training run (uses credits, ~1 hour)
    python train_model.py --wait           # start a run and wait until it finishes, then show results
    python train_model.py                  # start a run on the full dataset (~33k emails)
"""

import argparse
import csv
import os
import sys
import time

from adaption import Adaption, AdaptionError
from dotenv import load_dotenv

KAGGLE_URL = "https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data"
KAGGLE_FILES = ["enron_spam_data.csv"]

# PROMPT_TEMPLATE's instruction line in app.py.
UNIVERSAL_PROMPT = "Classify the following email as either 'spam' or 'ham'. Respond with one word."


# The run that produced the model used by this project.
FINISHED_EXPERIMENT_ID = "522ba5c5-82f7-49a2-ace7-e8fd14eb0a40"


def count_rows(path: str, column: str) -> tuple[int, dict]:
    """Return (row count, label counts) for a CSV file in data/, or (0, {}) if missing."""
    if not os.path.exists(path):
        return 0, {}
    csv.field_size_limit(10**8)
    counts: dict = {}
    total = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            counts[row[column]] = counts.get(row[column], 0) + 1
    return total, counts


def print_data_summary() -> None:
    print("=" * 60)
    print("DATA")
    print("=" * 60)
    total, counts = count_rows("data/enron_spam_data.csv", "Spam/Ham")
    if not total:
        print("Data files are missing. Run: python download_data.py")
        return
    print(f"Original dataset (Enron Spam, Kaggle): {total} emails  {counts}")
    n, c = count_rows("data/adapted_training_data.csv", "enhanced_completion")
    print(f"Training data  (data/adapted_training_data.csv): {n} emails  {c}")
    n, c = count_rows("data/test_set.csv", "Spam/Ham")
    print(f"Testing data   (data/test_set.csv): {n} emails  {c}")


def print_run(run) -> None:
    d = run.to_dict()
    hp = d.get("best_hyperparams") or {}
    print()
    print("=" * 60)
    print("ALGORITHM")
    print("=" * 60)
    print(f"Base model       : {d.get('model')}")
    print(f"Training method  : {d.get('training_method')} fine-tuning with {str(hp.get('training_type', '')).upper()}")
    print(f"LoRA             : rank {hp.get('lora_r')}, alpha {hp.get('lora_alpha')}, dropout {hp.get('lora_dropout')}")
    print(f"Trained modules  : {hp.get('lora_trainable_modules')}")
    print(f"Epochs           : {hp.get('n_epochs')}")
    print(f"Learning rate    : {hp.get('learning_rate')} ({hp.get('lr_scheduler_type')} schedule)")
    print(f"Weight decay     : {hp.get('weight_decay')}")
    print()
    print("=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Experiment id    : {d.get('id')}")
    print(f"Status           : {d.get('status')}")
    print(f"Iterations       : {d.get('iterations_completed')} of {d.get('max_iterations')}")
    print(f"Best win rate    : {d.get('best_win_rate')} (target {d.get('target_win_rate')})")
    print("Note: win rate is Adaption's comparison score, not accuracy.")
    if d.get("error"):
        print(f"Error            : {d['error']}")


def wait_for_run(client, run_id: str):
    """Poll until the training run finishes, printing its status."""
    while True:
        run = client.autoscientist.get(run_id)
        print(f"  [{time.strftime('%H:%M:%S')}] training status: {run.status}")
        if run.status not in ("pending", "queued", "running"):
            return run
        time.sleep(60)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-rows", type=int, help="limit rows processed (lower credit cost)")
    parser.add_argument("--wait", action="store_true", help="wait for training to finish and print the results")
    parser.add_argument("--show-results", action="store_true", help="only show the data, algorithm and results of the finished run")
    args = parser.parse_args()

    load_dotenv()
    if not os.getenv("ADAPTION_API_KEY"):
        print("ADAPTION_API_KEY is not set. Copy .env.example to .env and fill it in.", file=sys.stderr)
        return 1

    client = Adaption()  # reads ADAPTION_API_KEY from the environment

    if args.show_results:
        print_data_summary()
        print_run(client.autoscientist.get(FINISHED_EXPERIMENT_ID))
        return 0

    # 1. Import from Kaggle into Adaption's cloud (needs Kaggle credentials
    #    registered in your Adaption API keys settings).
    print("Importing dataset from Kaggle...")
    dataset = client.datasets.create(source={"url": KAGGLE_URL, "files": KAGGLE_FILES})
    print(f"dataset_id: {dataset.dataset_id}")

    status = client.datasets.wait_for_completion(dataset.dataset_id)
    if status.status == "failed":
        message = (status.error_data and status.error_data.message) or "unknown error"
        raise RuntimeError(f"Dataset import failed: {message}")
    print(f"Imported {status.row_count} rows (the full dataset).")

    # 2. Adapt. Prompt rephrasing and reasoning traces are turned off so the
    #    training prompts match what app.py sends and the completions stay a
    #    single word. The blueprint pins the label format.
    adapt_args = dict(
        column_mapping={
            "universal_prompt": UNIVERSAL_PROMPT,
            "context": ["Subject", "Message"],
            "completion": "Spam/Ham",
        },
        recipe_specification={
            "recipes": {
                "deduplication": True,
                "prompt_rephrase": False,
                "reasoning_traces": False,
            }
        },
        brand_controls={
            "length": "minimal",
            "blueprint": "Answer with exactly one lowercase word: spam or ham. No punctuation or explanation.",
        },
    )
    if args.max_rows:
        adapt_args["job_specification"] = {"max_rows": args.max_rows}

    estimate = client.datasets.adapt(dataset.dataset_id, estimate=True, **adapt_args)
    print(f"Estimated credits: {estimate.estimated_credits_consumed}")

    print("Adapting dataset (this can take a while)...")
    client.datasets.adapt(dataset.dataset_id, **adapt_args)
    status = client.datasets.wait_for_completion(dataset.dataset_id)
    if status.status != "succeeded":
        message = (status.error_data and status.error_data.message) or status.status
        raise RuntimeError(f"Adaptation did not succeed: {message}")
    print("Adaptation finished. Rows used for training are limited by --max-rows and deduplication.")

    # 3. Launch training.
    run = client.autoscientist.create(dataset_id=dataset.dataset_id)
    print()
    print(f"Training started. experiment_id: {run.id} (status: {run.status})")
    if args.wait:
        print("Waiting for training to finish (about an hour)...")
        run = wait_for_run(client, run.id)
        print_data_summary()
        print_run(run)
        return 0 if run.status == "succeeded" else 1
    print()
    print("Next steps:")
    print("  1. Training takes a while. Check progress in the Adaption dashboard, or run:")
    print(f"       python -c \"from adaption import Adaption; print(Adaption().autoscientist.get('{run.id}').status)\"")
    print("  2. When the run succeeds, open https://adaptionlabs.ai/app/inference-stacks,")
    print("     create an Inference Stack, and select the trained model from this experiment.")
    print("  3. Copy the stack's model ID (e.g. stack/email-spam-classifier) into")
    print("     ADAPTION_MODEL_ID in your .env file.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AdaptionError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
