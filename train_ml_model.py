"""Train the spam classifier: TF-IDF features + Multinomial Naive Bayes.

Data:      SpamAssassin public corpus (real emails, labeled spam or ham)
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
import sys
import tarfile
import urllib.request
from email import policy

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

BASE_URL = "https://spamassassin.apache.org/old/publiccorpus/"
# archive name -> label
ARCHIVES = {
    "20030228_easy_ham.tar.bz2": "ham",
    "20030228_easy_ham_2.tar.bz2": "ham",
    "20030228_hard_ham.tar.bz2": "ham",
    "20030228_spam.tar.bz2": "spam",
    "20050311_spam_2.tar.bz2": "spam",
}
DATA_FILE = "data/spamassassin_emails.csv"
MODEL_FILE = "model/spam_model.joblib"
RESULTS_FILE = "data/ml_results.json"
TEST_SIZE = 0.2
SEED = 42
MAX_BODY = 5000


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


def build_dataset() -> None:
    """Download the corpus and write data/spamassassin_emails.csv."""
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
    with open(DATA_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Subject", "Message", "Spam/Ham", "Source"])
        writer.writerows(rows)
    print(f"  saved {len(rows)} emails to {DATA_FILE}")


def load_rows():
    texts, labels = [], []
    with open(DATA_FILE, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            texts.append(row["Subject"] + "\n" + row["Message"])
            labels.append(row["Spam/Ham"])
    return texts, labels


def save_csv(path, texts, labels):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Text", "Spam/Ham"])
        writer.writerows(zip(texts, labels))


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


def main() -> int:
    if not os.path.exists(DATA_FILE):
        print("Downloading the SpamAssassin corpus (about 7 MB)...")
        build_dataset()

    texts, labels = load_rows()
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=SEED, stratify=labels
    )
    save_csv("data/ml_train.csv", x_train, y_train)
    save_csv("data/ml_test.csv", x_test, y_test)

    def counts(y):
        return {k: y.count(k) for k in ("ham", "spam")}

    print("=" * 62)
    print("DATA  (SpamAssassin public corpus)")
    print("=" * 62)
    print(f"All emails      : {len(texts)}  {counts(labels)}   ({DATA_FILE})")
    print(f"Training set    : {len(x_train)}  {counts(y_train)}   (data/ml_train.csv)")
    print(f"Testing set     : {len(x_test)}  {counts(y_test)}   (data/ml_test.csv)")
    print(f"Split           : {int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test, stratified, seed {SEED}")

    print()
    print("=" * 62)
    print("TRAINING AND TESTING  (Naive Bayes)")
    print("=" * 62)
    model = make_pipeline(MultinomialNB(alpha=0.1))
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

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

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"algorithm": "TF-IDF + Multinomial Naive Bayes", "dataset": "SpamAssassin public corpus",
                   "total_emails": len(texts), "train_size": len(x_train), "test_size": len(x_test),
                   "seed": SEED, "scores": scores,
                   "confusion_matrix": {"spam_as_spam": tp, "spam_as_ham": fn, "ham_as_spam": fp, "ham_as_ham": tn}},
                  f, indent=2)
    print()
    print(f"Saved the model to {MODEL_FILE} and the scores to {RESULTS_FILE}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
