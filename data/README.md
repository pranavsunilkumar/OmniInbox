# Data and algorithms used in OmniInbox

OmniInbox uses two kinds of models. Everything is in this folder, and the scripts regenerate it.

| Part | Algorithm | Data | Script |
|---|---|---|---|
| **Spam detection (live app)** | Classic machine learning: TF-IDF + Naive Bayes | SpamAssassin corpus | `train_ml_model.py` |
| Summary, reply, briefing | LLM (Gemma 4 31B on Adaption), prompt only | none | `app.py` |
| Fine-tuning experiment | LoRA fine-tuning of Mixtral-8x7B | Enron spam data | `train_model.py` |

---

## 1. Spam detection: classic machine learning (used by the app)

**Algorithm:** each email's subject and text is turned into numbers with **TF-IDF** (word and word-pair frequencies, English stop words removed, up to 100,000 features). A **Multinomial Naive Bayes** classifier then predicts spam or ham. It is supervised learning. The trained model is saved as `model/spam_model.joblib`.

In a trial on the same split, a Linear SVM scored slightly higher (98.98% accuracy, 7 spam missed instead of 16), but Naive Bayes was chosen as the project algorithm.

**Data:** SpamAssassin public corpus (https://spamassassin.apache.org/old/publiccorpus/), real emails with reliable labels. After removing duplicates: 5,907 emails (4,108 ham, 1,799 spam).

| File | Rows | What it is |
|---|---|---|
| `spamassassin_emails.csv` | 5,907 | The full dataset (Subject, Message, Spam/Ham, Source) |
| `ml_train.csv` | 4,725 | **Training data** (80%) |
| `ml_test.csv` | 1,182 | **Testing data** (20%), never used for training |
| `ml_results.json` | | Scores and confusion matrix |

The split is stratified (same spam share in both parts) with seed 42.

**Results on the 1,182 test emails:**

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| **0.9805** | 0.9801 | 0.9556 | 0.9677 |

Precision, recall and F1 are for the spam class. Confusion matrix:

| | Predicted spam | Predicted ham |
|---|---|---|
| Actual spam (360) | 344 | 16 |
| Actual ham (822) | 7 | 815 |

Run `python train_ml_model.py` to see this output again.

**Caveat:** the SpamAssassin emails date from 2002 to 2005. Today's spam and phishing look different, so real-world accuracy is likely lower than these numbers.

## 2. Why the Enron dataset was not used for the ML model

The Kaggle Enron dataset (`enron_spam_data.csv`, 33,716 emails) looked ideal, and a first test gave 99.94% accuracy. That score was wrong:

- The spam rows are 90% from 2004 and 2005, and the ham rows are from 1999 to 2002. A model can separate them by date alone.
- Its top "ham" words were `ect`, `hou`, `vince`, `2000` and its top "spam" words were `2002`, `date 02`. It had learned dates and company names, not spam.
- It labeled obvious spam such as "You WON a free prize!!!" as ham.
- Half of the "spam" rows mention Enron business terms, and many look like ordinary business email.

So the model was trained on SpamAssassin instead, where the same demo emails are classified correctly.

## 3. Fine-tuning experiment on Adaption (Enron data)

| Item | Value |
|---|---|
| Base model | Mixtral-8x7B-Instruct-v0.1 (mixture-of-experts transformer) |
| Method | Instruction fine-tuning with LoRA (rank 16, alpha 32, dropout 0.1, on q, k, v, o attention layers) |
| Settings | 2 epochs, learning rate 3e-5, cosine schedule, found by Adaption AutoScientist in 3 iterations |
| Best win rate | 0.7464 (target 0.90). This is Adaption's comparison score, not accuracy |
| Files | `adapted_training_data.csv` (1,942 training rows, 1,907 ham and 35 spam), `test_set.csv` (200 emails), `training_run.json` |

`train_model.py` ran with `--max-rows 2000`, which left 1,942 rows after deduplication. The rows are the earliest emails by date and almost all ham, so this training data is weak, and it carries the label problem described above. This model is not used by the app, and its accuracy has not been measured. Run `python train_model.py --show-results` to print these details.

## Files

| File | Source |
|---|---|
| `enron_spam_data.csv` | Original Kaggle file, not committed (54 MB). Create it with `python download_data.py` |
| `adapted_training_data.csv`, `test_set.csv`, `training_run.json` | Created by `python download_data.py` |
| `spamassassin_emails.csv`, `ml_train.csv`, `ml_test.csv`, `ml_results.json` | Created by `python train_ml_model.py` |
