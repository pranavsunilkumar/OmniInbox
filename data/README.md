# Data and algorithms used in OmniInbox

OmniInbox uses two kinds of models. Everything is in this folder, and the scripts regenerate it.

| Part | Algorithm | Data | Script |
|---|---|---|---|
| **Spam detection (live app)** | Classic machine learning: TF-IDF + Naive Bayes | Enron spam (Kaggle) + SpamAssassin | `train_ml_model.py` |
| Summary, reply, briefing | LLM (Gemma 4 31B on Adaption), prompt only | none | `app.py` |
| Fine-tuning experiment (not used by the app) | LoRA fine-tuning of Mixtral-8x7B | Enron spam data (other Kaggle copy) | `archive/train_model.py` |

---

## 1. Spam detection: classic machine learning (used by the app)

**Algorithm:** each email's subject and text is turned into numbers with **TF-IDF** (word and word-pair frequencies, English stop words removed, up to 100,000 features). A **Multinomial Naive Bayes** classifier then predicts spam or ham. It is supervised learning. The trained model is saved as `model/spam_model.joblib`.

**Data: two real, labeled email datasets, combined**

| Dataset | Source | Emails used |
|---|---|---|
| **Enron Spam dataset (Kaggle)** | "Spam Mails Dataset" by venky73, https://www.kaggle.com/datasets/venky73/spam-mails-dataset. It is the `enron1` part of the Enron-Spam corpus (Metsis, Androutsopoulos and Paliouras). Ham is real Enron employee email | 4,893 (3,432 ham, 1,461 spam) |
| SpamAssassin public corpus | https://spamassassin.apache.org/old/publiccorpus/ | 5,907 (4,108 ham, 1,799 spam) |
| **Total** | | **10,800** (7,540 ham, 3,260 spam) |

After removing duplicates. The SpamAssassin data is added because Enron's ham is only Enron business email: trained on Enron alone, the model called ordinary non-Enron email spam (for example, a college project notice).

| File | Rows | What it is |
|---|---|---|
| `enron_spam_kaggle.csv` | 5,171 | The original Enron spam file from Kaggle (columns: label, text, label_num) |
| `spamassassin_emails.csv` | 5,907 | The SpamAssassin emails (Subject, Message, Spam/Ham, Source) |
| `ml_train.csv` | 8,640 | **Training data** (80%). Columns: Text, Spam/Ham, Source |
| `ml_test.csv` | 2,160 | **Testing data** (20%), never used for training |
| `ml_results.json` | | Scores, per-dataset accuracy and confusion matrix |

The split is stratified (same spam share in both parts) with seed 42.

**Results on the 2,160 test emails:**

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| **0.9764** | 0.9793 | 0.9417 | 0.9601 |

Precision, recall and F1 are for the spam class. Confusion matrix:

| | Predicted spam | Predicted ham |
|---|---|---|
| Actual spam (652) | 614 | 38 |
| Actual ham (1,508) | 13 | 1,495 |

Accuracy by dataset: Enron 97.03% (975 test emails), SpamAssassin 98.14% (1,185 test emails).

Run `python train_ml_model.py` to see this output again.

**Caveat:** the emails date from 2000 to 2005. Today's spam and phishing look different, so real-world accuracy is likely lower than these numbers.

## 2. A problem with the other Enron file on Kaggle

An earlier attempt used a different Kaggle file, "Enron Spam Data" by marcelwiechmann (33,716 emails). It is not usable: its 17,171 spam rows contain only **6 distinct emails** (one repeated 944 times in 2002 alone), and they read like ordinary business email. That is why a first test scored 99.94%, and the model labeled "You WON a free prize!!!" as ham. All versions of that file have the same flaw. The venky73 dataset above has about 1,462 distinct spam emails.

## 3. Fine-tuning experiment on Adaption (not used by the app)

| Item | Value |
|---|---|
| Base model | Mixtral-8x7B-Instruct-v0.1 (mixture-of-experts transformer) |
| Method | Instruction fine-tuning with LoRA (rank 16, alpha 32, dropout 0.1, on q, k, v, o attention layers) |
| Settings | 2 epochs, learning rate 3e-5, cosine schedule, found by Adaption AutoScientist in 3 iterations |
| Best win rate | 0.7464 (target 0.90). This is Adaption's comparison score, not accuracy |

It was trained on 1,942 rows (1,907 ham, 35 spam) from the flawed marcelwiechmann file, so its data is weak and its accuracy was never measured. Its files are in the `archive/` folder (see `archive/README.md`). Run `cd archive` then `python train_model.py --show-results` to print the details.
