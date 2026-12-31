"""Train the spam classifier: TF-IDF features + Multinomial Naive Bayes.

Data (two real, labeled email datasets, combined):
  1. Enron Spam dataset from Kaggle: "Spam Mails Dataset" by venky73
     https://www.kaggle.com/datasets/venky73/spam-mails-dataset
     (the enron1 part of the Enron-Spam corpus by Metsis et al.)
  2. SpamAssassin public corpus
     https://spamassassin.apache.org/old/publiccorpus/
Pipeline:  email text -> TF-IDF features -> Naive Bayes -> spam / ham

The trained model is tested on emails it never saw, then saved to
model/spam_model.joblib. The OmniInbox backend (app.py) uses it to classify emails.

Usage:
    python train_ml_model.py
"""

import csv
import email
import io
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
from email import policy

import joblib
import kagglehub
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Dataset 1: Enron spam (Kaggle)
KAGGLE_DATASET = "venky73/spam-mails-dataset"
ENRON_FILE = "data/enron_spam_kaggle.csv"

# Dataset 2: SpamAssassin. Archive name -> label
BASE_URL = "https://spamassassin.apache.org/old/publiccorpus/"
ARCHIVES = {
    "20030228_easy_ham.tar.bz2": "ham",
    "20030228_easy_ham_2.tar.bz2": "ham",
    "20030228_hard_ham.tar.bz2": "ham",
    "20030228_spam.tar.bz2": "spam",
    "20050311_spam_2.tar.bz2": "spam",
}
SPAMASSASSIN_FILE = "data/spamassassin_emails.csv"

MODEL_FILE = "model/spam_model.joblib"
RESULTS_FILE = "data/ml_results.json"
TEST_SIZE = 0.2
SEED = 42
MAX_BODY = 5000
csv.field_size_limit(10**8)


def body_text(msg) -> str:
    """Plain text of an email. Uses the text/plain part, or strips tags from HTML."""
    plain = msg.get_body(preferencelist=("plain",))
    if plain is not None:
        try:
            return plain.get_content()
        except Exception:
            pass
    html = msg.get_body(preferencelist=("html",))
    if html is not None:
        try:
            return re.sub(r"<[^>]+>", " ", html.get_content())
        except Exception:
            pass
    return ""


def download_enron() -> None:
    """Copy the Enron spam CSV from Kaggle into data/."""
    os.makedirs("data", exist_ok=True)
    folder = kagglehub.dataset_download(KAGGLE_DATASET)
    shutil.copy(os.path.join(folder, "spam_ham_dataset.csv"), ENRON_FILE)
    print(f"  saved the Kaggle Enron dataset to {ENRON_FILE}")


def download_spamassassin() -> None:
    """Download the SpamAssassin corpus and write data/spamassassin_emails.csv."""
    os.makedirs("data", exist_ok=True)
    seen, rows = set(), []
    for name, label in ARCHIVES.items():
        print(f"  downloading {name} ...")
        raw = urllib.request.urlopen(BASE_URL + name, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:bz2") as tar:
            for member in tar:
                if not member.isfile() or os.path.basename(member.name) == "cmds":
                    continue
                msg = email.message_from_bytes(tar.extractfile(member).read(), policy=policy.default)
                subject = " ".join(str(msg.get("Subject", "")).split())
                body = " ".join(body_text(msg).split())[:MAX_BODY]
                if not (subject or body) or (subject, body) in seen:
                    continue
                seen.add((subject, body))
                rows.append((subject, body, label, name))
    with open(SPAMASSASSIN_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Subject", "Message", "Spam/Ham", "Source"])
        writer.writerows(rows)
    print(f"  saved {len(rows)} emails to {SPAMASSASSIN_FILE}")


def load_rows():
    """Return (texts, labels, sources) from both datasets, without duplicates."""
    texts, labels, sources, seen = [], [], [], set()

    # Enron: one "text" column that starts with "Subject: ..."
    with open(ENRON_FILE, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            subject, _, body = row["text"].partition("\n")
            subject = " ".join(subject.replace("Subject:", "", 1).split())
            body = " ".join(body.split())[:MAX_BODY]
            if not (subject or body) or (subject, body) in seen:
                continue
            seen.add((subject, body))
            texts.append(subject + "\n" + body)
            labels.append(row["label"])
            sources.append("Enron")

    with open(SPAMASSASSIN_FILE, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["Subject"], row["Message"]) in seen:
                continue
            seen.add((row["Subject"], row["Message"]))
            texts.append(row["Subject"] + "\n" + row["Message"])
            labels.append(row["Spam/Ham"])
            sources.append("SpamAssassin")
    return texts, labels, sources


def save_csv(path, texts, labels, sources):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Text", "Spam/Ham", "Source"])
        writer.writerows(zip(texts, labels, sources))


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),      # single words and word pairs
            min_df=2,                # ignore words seen in fewer than 2 emails
            max_df=0.9,              # ignore words in more than 90% of emails
            sublinear_tf=True,       # dampen very frequent words
            max_features=100_000,
        )),
        ("clf", classifier),
    ])


def counts(y):
    return {k: y.count(k) for k in ("ham", "spam")}


def main() -> int:
    if not os.path.exists(ENRON_FILE):
        print("Downloading the Enron spam dataset from Kaggle (about 5 MB)...")
        download_enron()
    if not os.path.exists(SPAMASSASSIN_FILE):
        print("Downloading the SpamAssassin corpus (about 7 MB)...")
        download_spamassassin()

    texts, labels, sources = load_rows()
    idx_train, idx_test = train_test_split(
        range(len(texts)), test_size=TEST_SIZE, random_state=SEED, stratify=labels
    )
    pick = lambda items, idx: [items[i] for i in idx]
    x_train, y_train, s_train = pick(texts, idx_train), pick(labels, idx_train), pick(sources, idx_train)
    x_test, y_test, s_test = pick(texts, idx_test), pick(labels, idx_test), pick(sources, idx_test)
    save_csv("data/ml_train.csv", x_train, y_train, s_train)
    save_csv("data/ml_test.csv", x_test, y_test, s_test)

    print("=" * 62)
    print("DATA  (Enron spam from Kaggle + SpamAssassin)")
    print("=" * 62)
    for name in ("Enron", "SpamAssassin"):
        ys = [l for l, s in zip(labels, sources) if s == name]
        print(f"{name:<15} : {len(ys)}  {counts(ys)}")
    print(f"All emails      : {len(texts)}  {counts(labels)}")
    print(f"Training set    : {len(x_train)}  {counts(y_train)}   (data/ml_train.csv)")
    print(f"Testing set     : {len(x_test)}  {counts(y_test)}   (data/ml_test.csv)")
    print(f"Split           : {int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test, stratified, seed {SEED}")

    print()
    print("=" * 62)
    print("TRAINING AND TESTING  (Naive Bayes)")
    print("=" * 62)
    model = make_pipeline(MultinomialNB(alpha=0.1))
    model.fit(x_train, y_train)
    pred = list(model.predict(x_test))

    scores = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, pos_label="spam"),
        "recall": recall_score(y_test, pred, pos_label="spam"),
        "f1": f1_score(y_test, pred, pos_label="spam"),
    }
    (tp, fn), (fp, tn) = confusion_matrix(y_test, pred, labels=["spam", "ham"]).tolist()

    print(f"Accuracy  : {scores['accuracy']:.4f}")
    print(f"Precision : {scores['precision']:.4f}   (of emails called spam, how many were spam)")
    print(f"Recall    : {scores['recall']:.4f}   (of all real spam, how much was caught)")
    print(f"F1 score  : {scores['f1']:.4f}")
    print()
    print("Confusion matrix on the test set:")
    print(f"{'':<18}{'Predicted spam':>16}{'Predicted ham':>15}")
    print(f"{'Actual spam':<18}{tp:>16}{fn:>15}")
    print(f"{'Actual ham':<18}{fp:>16}{tn:>15}")
    print()
    print(f"Wrongly blocked good emails (false positives): {fp}")
    print(f"Spam that got through (false negatives)      : {fn}")

    print()
    print("Accuracy per dataset (test emails only):")
    per_source = {}
    for name in ("Enron", "SpamAssassin"):
        pairs = [(t, p) for t, p, s in zip(y_test, pred, s_test) if s == name]
        acc = sum(t == p for t, p in pairs) / len(pairs)
        per_source[name] = {"test_emails": len(pairs), "accuracy": acc}
        print(f"  {name:<14}: {acc:.4f}  ({len(pairs)} test emails)")

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"algorithm": "TF-IDF + Multinomial Naive Bayes",
                   "datasets": ["Enron spam (Kaggle: venky73/spam-mails-dataset)", "SpamAssassin public corpus"],
                   "total_emails": len(texts), "train_size": len(x_train), "test_size": len(x_test),
                   "seed": SEED, "scores": scores, "accuracy_per_dataset": per_source,
                   "confusion_matrix": {"spam_as_spam": tp, "spam_as_ham": fn, "ham_as_spam": fp, "ham_as_ham": tn}},
                  f, indent=2)
    print()
    print(f"Saved the model to {MODEL_FILE} and the scores to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
