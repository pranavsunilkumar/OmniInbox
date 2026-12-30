"""Put all the project's data into the data/ folder so it can be opened in the IDE.

Files created in data/:
  enron_spam_data.csv          the full original dataset from Kaggle (33,716 emails)
  adapted_training_data.csv    the rows Adaption actually trained on
  training_run.json            the training run: algorithm, settings and scores
  test_set.csv                 200 emails (100 spam, 100 ham) the model never trained on

Usage: python download_data.py
"""

import csv
import json
import os
import random
import shutil
import sys

import kagglehub
from adaption import Adaption
from dotenv import load_dotenv

DATASET_ID = "45fef7c8-5ba1-466f-b2b0-d2ef284e1e70"
EXPERIMENT_ID = "522ba5c5-82f7-49a2-ace7-e8fd14eb0a40"
TEST_PER_CLASS = 100
SEED = 42

csv.field_size_limit(10**8)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return (row["Subject"].strip(), row["Message"].strip())


def main() -> int:
    load_dotenv()
    if not os.getenv("ADAPTION_API_KEY"):
        print("ADAPTION_API_KEY is not set. Fill in .env first.", file=sys.stderr)
        return 1
    os.makedirs("data", exist_ok=True)
    client = Adaption()

    print("1/4 Copying the original Kaggle dataset...")
    folder = kagglehub.dataset_download("marcelwiechmann/enron-spam-data")
    shutil.copy(os.path.join(folder, "enron_spam_data.csv"), "data/enron_spam_data.csv")

    print("2/4 Downloading the training data from Adaption...")
    client.datasets.download(DATASET_ID, file_format="csv").write_to_file("data/adapted_training_data.csv")

    print("3/4 Saving the training run details...")
    run = client.autoscientist.get(EXPERIMENT_ID)
    with open("data/training_run.json", "w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2, default=str)

    print("4/4 Building the test set (emails the model never trained on)...")
    original = read_csv("data/enron_spam_data.csv")
    trained_on = {key(r) for r in read_csv("data/adapted_training_data.csv")}
    unseen = [r for r in original if key(r) not in trained_on]
    rng = random.Random(SEED)
    test = []
    for label in ("spam", "ham"):
        pool = [r for r in unseen if r["Spam/Ham"] == label]
        test += rng.sample(pool, TEST_PER_CLASS)
    rng.shuffle(test)
    with open("data/test_set.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Subject", "Message", "Spam/Ham"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(test)

    print("Done. Open the data/ folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
