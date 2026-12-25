"""Train the spam classifier on Adaption.

The Enron Spam dataset is imported by Adaption's servers straight from Kaggle.
Nothing is downloaded to this machine.

Usage:
    python train_model.py                 # full dataset (~33k emails)
    python train_model.py --max-rows 2000 # cheaper trial run
"""

import argparse
import os
import sys

from adaption import Adaption, AdaptionError
from dotenv import load_dotenv

KAGGLE_URL = "https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data"
KAGGLE_FILES = ["enron_spam_data.csv"]

# Must match PROMPT_TEMPLATE's instruction line in app.py.
UNIVERSAL_PROMPT = "Classify the following email as either 'spam' or 'ham'. Respond with one word."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-rows", type=int, help="limit rows processed (lower credit cost)")
    args = parser.parse_args()

    load_dotenv()
    if not os.getenv("ADAPTION_API_KEY"):
        print("ADAPTION_API_KEY is not set. Copy .env.example to .env and fill it in.", file=sys.stderr)
        return 1

    client = Adaption()  # reads ADAPTION_API_KEY from the environment

    # 1. Import from Kaggle into Adaption's cloud (needs Kaggle credentials
    #    registered in your Adaption API keys settings).
    print("Importing dataset from Kaggle...")
    dataset = client.datasets.create(source={"url": KAGGLE_URL, "files": KAGGLE_FILES})
    print(f"dataset_id: {dataset.dataset_id}")

    status = client.datasets.wait_for_completion(dataset.dataset_id)
    if status.status == "failed":
        message = (status.error_data and status.error_data.message) or "unknown error"
        raise RuntimeError(f"Dataset import failed: {message}")
    print(f"Imported {status.row_count} rows.")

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
    print(f"Adapted {status.row_count} rows.")

    # 3. Launch training.
    run = client.autoscientist.create(dataset_id=dataset.dataset_id)
    print()
    print(f"Training started. experiment_id: {run.id} (status: {run.status})")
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
