# OmniInbox: Explanation, Demo Guide and Build Procedure

Use this for the viva, the demo and the report. Section 4 explains what accuracy figures exist and how to talk about them honestly.

---

## 1. Project explanation

### 1.1 One-minute pitch

OmniInbox is a Gmail-style email inbox powered by a large language model (LLM). It reads each email and decides whether it is **spam** or **ham** (a normal email). Spam goes to a Spam folder automatically. The same AI can also **summarize** an email, **write a reply**, and produce a **daily briefing** across several email accounts, so the user reads and writes less.

### 1.2 Problem

- Spam and phishing waste time and can steal passwords and money.
- People with several accounts must check each one and read every message.
- Classic spam filters only label mail. They do not summarize, draft replies, or prioritize.

### 1.3 Objective

Build a working web inbox that uses a cloud LLM to (1) filter spam, (2) summarize emails, (3) draft replies, and (4) give a daily briefing, with a familiar Gmail-like interface.

### 1.4 Key terms (know these for questions)

| Term | Meaning |
|---|---|
| Spam / Ham | Unwanted email / legitimate email |
| LLM | Large language model, a neural network trained on large amounts of text |
| Fine-tuning | Further training a pre-trained model on your own data for one task |
| LoRA | Low-Rank Adaptation. Trains small extra matrices instead of the whole model, so fine-tuning is cheap |
| Prompting (zero-shot) | Giving the model an instruction without training examples |
| Inference | Using a trained model to get answers |
| API | A way for programs to talk to each other over HTTP |
| FastAPI | A Python framework for building APIs |
| Adaption Labs | The cloud platform used for dataset preparation, training and hosting the model |
| AutoScientist | Adaption's service that automatically picks training settings and runs fine-tuning experiments |

### 1.5 Dataset

- **Enron Spam dataset from Kaggle**: "Spam Mails Dataset" by venky73 (https://www.kaggle.com/datasets/venky73/spam-mails-dataset), the `enron1` part of the Enron-Spam corpus. 4,893 emails after removing duplicates (3,432 ham, 1,461 spam). Ham is real Enron employee email.
- **SpamAssassin public corpus** (https://spamassassin.apache.org/old/publiccorpus/): 5,907 emails (4,108 ham, 1,799 spam). It is added so the model also handles non-Enron email.
- Combined: 10,800 labeled emails (7,540 ham, 3,260 spam).

### 1.6 How it works (architecture)

```
Browser (index.html)
   |  JSON over HTTP, localhost:8000
   v
FastAPI backend (app.py)   <- holds the secret API key, runs the ML model, builds prompts
   |                          |
   | /classify                | /summarize, /reply, /briefing (Adaption Python SDK)
   v                          v
ML model (TF-IDF + Naive Bayes,    Adaption Inference Stack -> Gemma 4 31B (cloud LLM)
model/spam_model.joblib, local)
```

1. The user opens an email or clicks a button in the page.
2. The page sends the subject and body to the backend.
3. For spam detection, the backend runs the trained ML model (TF-IDF features, then Naive Bayes) on the text. It is local, instant and free. For summaries, replies and the briefing, it wraps the text in a prompt for the cloud LLM.
4. The backend sends back `spam` or `ham` (or the generated text).
5. The page moves the email to Spam or keeps it in the Inbox and shows a label.

The API key lives only on the backend, so the browser never sees it.

### 1.7 Features

| Feature | What the user sees |
|---|---|
| Spam detection | Red "Spam" or green "Safe" label. Spam moves to the Spam folder |
| Report spam / Not spam | Manual correction with an Undo popup |
| Summary | Short summary and up to 3 action items |
| Suggested reply | Draft reply with Copy and Regenerate |
| Daily briefing | Popup with counts and an AI briefing (Overview, Priority, Can wait) |
| Multiple accounts (demo) | Three accounts in one inbox, with a filter per account |
| Gmail-style UI | Search, Inbox, Starred, Spam, All mail, star, delete with undo, compose window |
| Status light | "Model online" or "Backend offline" |

### 1.8 Technologies

Python 3.14, FastAPI, Uvicorn, Pydantic, python-dotenv, the `adaption` SDK, HTML, CSS, JavaScript (no framework), Git and GitHub.

---

## 2. The models: what the app uses

OmniInbox uses two kinds of models. Know the difference.

**A. Spam detection: classic machine learning (this is the ML algorithm)**
- Script: `train_ml_model.py`. Model file: `model/spam_model.joblib`. The backend (`app.py`) loads it for every `/classify` request.
- Algorithm: **TF-IDF features + Multinomial Naive Bayes**, supervised learning. Naive Bayes is the chosen algorithm.
- Data: Enron Spam dataset from Kaggle (venky73) plus the SpamAssassin corpus, 10,800 real labeled emails. 80% for training (8,640), 20% for testing (2,160).
- Everything is visible in the IDE: `data/ml_train.csv`, `data/ml_test.csv`, `data/ml_results.json`, `data/README.md`.

**B. Summary, reply and briefing: LLM**
- Gemma 4 31B Instruct on Adaption, used only through prompts. No training.

**C. Fine-tuning experiment (not used by the app)**
- Mixtral-8x7B fine-tuned with LoRA on 1,942 Enron emails through Adaption AutoScientist (win rate 0.7464, target 0.90). This model was not deployed and its accuracy was not measured. It used a different Kaggle Enron file (marcelwiechmann) that turned out to be flawed, and the training data was weak: 1,907 ham and only 35 spam.

**Why two Kaggle Enron files, and why also SpamAssassin?** The Kaggle file "Enron Spam Data" (marcelwiechmann, 33,716 emails) is flawed: its 17,171 spam rows contain only 6 distinct emails, so a first test scored 99.94% by memorizing them and called "You WON a free prize!!!" ham. We use the venky73 Enron dataset instead, which has about 1,462 distinct real spam emails. Its ham is only Enron business email, so on its own the model called normal non-Enron mail spam. Adding SpamAssassin fixed that.

Suggested wording: "The app detects spam with a classic ML pipeline, TF-IDF plus Naive Bayes, trained on the Enron spam dataset from Kaggle plus the SpamAssassin corpus and tested on 2,160 unseen emails. An LLM handles summaries and replies."

---
## 3. Step-by-step: how we built it

1. **Defined the idea.** An AI inbox that filters spam, based on the "OmniInbox AI" demo layout.
2. **Set up the project.** Created a folder and a Python virtual environment (`python -m venv .venv`), then activated it.
3. **Installed dependencies** from `requirements.txt`: `adaption`, `fastapi`, `uvicorn`, `pydantic`, `python-dotenv`.
4. **Created accounts and keys.**
   - An Adaption API key (starts with `pt_live_`).
   - A Kaggle API token (`kaggle.json`). Its username and key were added in the Adaption dashboard, because Adaption imports the data on its own servers.
5. **Stored secrets safely.** Put the key in a `.env` file, listed `.env` in `.gitignore`, and committed only `.env.example` with placeholders.
6. **Wrote `train_model.py`.** It imports the Kaggle dataset into Adaption, adapts it into instruction examples (prompt + Subject + Message -> label), prints a credit estimate, and starts AutoScientist training.
7. **Fixed an authentication error.** The first run failed with "401 Invalid or revoked API key" because `.env` still held the placeholder key. Replacing it with the real key fixed it.
8. **Trained the model.** Ran `python train_model.py`. It imported 33,716 rows, adapted the first 1,942 after the `--max-rows 2000` limit and deduplication (about 20 estimated credits), and training ran for about an hour in the cloud until the status was `succeeded`.
9. **Created an Inference Stack.** In the Adaption dashboard we created a stack to serve a model. The trained Mixtral model was not in the list, so the stack uses Gemma 4 31B Instruct (`stack/gemma-4-31b-it-1`). We put this ID in `.env` as `ADAPTION_MODEL_ID`.
10. **Wrote the backend `app.py`.** A FastAPI server with `/health` and `/classify`. It builds the prompt, calls the model, validates that the answer is `spam` or `ham`, and turns API errors into clear messages. CORS is enabled so the HTML page can call it.
11. **Tested the backend.** Sent a spam email and a normal email. Got `spam` and `ham`.
12. **Built the first page.** A simple form to paste an email and see the result.
13. **Redesigned the interface** as a Gmail-style inbox: sidebar, email list, reading view, compose window, search, star, delete, and report spam with undo. The inbox is saved in the browser's localStorage.
14. **Added AI features.** New backend endpoints `/summarize`, `/reply` and `/briefing`, and page buttons for each. Added three demo accounts with an account filter.
15. **Tested the new features.** Called each endpoint with a sample work email and checked the summary, reply and briefing.
16. **Added a classic ML model for spam detection** (`train_ml_model.py`). We downloaded the Enron spam dataset from Kaggle and the SpamAssassin corpus, combined them (10,800 emails), split them 80/20, built TF-IDF features, and trained a Naive Bayes classifier. A first attempt on the Enron data gave a suspicious 99.94% because the labels followed dates, so we switched datasets. It reached 97.64% accuracy on the test set and is saved to `model/spam_model.joblib`. The backend `/classify` now uses it.
17. **Renamed the project to OmniInbox** in the page, code and documents.
18. **Pushed to GitHub:** https://github.com/pranavsunilkumar/OmniInbox. Before pushing we checked that no API key was in any committed file.

---

## 4. Accuracy

### 4.1 Results of the ML model (measured)

Test set: 2,160 emails (1,508 ham, 652 spam) that the model never saw in training. Accuracy by dataset: Enron 97.03%, SpamAssassin 98.14%.

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| **0.9764** | 0.9793 | 0.9417 | 0.9601 |

Confusion matrix for Naive Bayes:

| | Predicted spam | Predicted ham |
|---|---|---|
| Actual spam | 614 | 38 |
| Actual ham | 13 | 1,495 |

13 good emails were wrongly marked as spam, and 38 spam emails got through. Run `python train_ml_model.py` to reproduce this output.

Manual check on 8 demo emails (spam, phishing, work, college, GitHub, friend): 8 of 8 correct.

### 4.2 What to say if asked "what is the accuracy?"

"The ML model reaches 97.64% accuracy on 2,160 held-out emails, with 97.9% precision and 94.2% recall for spam. The data is the Enron spam dataset from Kaggle plus the SpamAssassin corpus, from 2000 to 2005, so accuracy on today's spam would likely be lower."

### 4.3 Things to be honest about

- The Mixtral fine-tuning experiment has no accuracy figure. Its win rate (0.7464) is Adaption's comparison score and is not accuracy.
- The summary, reply and briefing features were checked by hand only, not with metrics.
- The first Enron file we tried (marcelwiechmann) gave 99.94% accuracy for the wrong reason: its spam is 6 distinct emails repeated. We replaced it with the venky73 Enron dataset.

### 4.4 Metric definitions (for questions)

- **Accuracy** = correct predictions / all predictions.
- **Precision** = of emails called spam, how many really were spam. Low precision means good emails get lost.
- **Recall** = of all real spam, how many were caught. Low recall means spam reaches the inbox.
- **F1** = the balance of precision and recall.
- For email, **false positives** (a real email marked spam) are usually worse than missed spam.

---
## 5. How to demonstrate (about 8 minutes)

### 5.1 Before the demo

1. Check that `.env` has the API key and `ADAPTION_MODEL_ID=stack/gemma-4-31b-it-1`.
2. Check you have credits and an internet connection.
3. In the VS Code terminal run `uvicorn app:app --reload --port 8000` and leave it running.
4. Open `index.html` in the browser. The top-right light should say **Model online**.
5. If the inbox looks messy, click **Reset demo inbox** in the sidebar.
6. Keep this page open as a backup: http://127.0.0.1:8000/docs.
7. Have a screenshot or screen recording ready in case the internet fails.

### 5.2 Demo script

| Minute | What to do | What to say |
|---|---|---|
| 0:00 | Show the inbox | "This is OmniInbox, a Gmail-style inbox where an LLM works behind the scenes." |
| 0:45 | Point to the Spam folder and labels | "Each email was classified automatically. Spam like the free-prize and phishing emails went to Spam." |
| 1:30 | Open the phishing email | "The banner explains why it is spam. If the AI is wrong, the user can click Not spam, and Undo works too." |
| 2:30 | Click **Check an email**, paste: subject `You WON a free prize!!!`, body `Click here to claim your free money now`, then Classify | "I paste any email and it is classified live. The page calls our backend, which calls the model." |
| 3:30 | Paste a normal one: subject `Meeting tomorrow`, body `Can we move the project review to 3pm? Thanks.` | "A normal email stays in the Inbox as Safe." |
| 4:15 | Open "Weekly sync: dashboard demo" and click **Summarize** | "The same model gives a summary and the action items." |
| 5:00 | Click **Suggest reply**, then **Copy** | "It drafts a reply. The user must review it, because the AI can add details that are not in the email." |
| 5:45 | Go back, click **Daily briefing** | "The briefing reads the emails from all accounts and tells the user what to do first." |
| 6:30 | Click an account in the sidebar | "Three accounts are merged into one inbox, and we can filter by account. These are demo accounts." |
| 7:00 | Open `/docs` or show the code briefly | "The backend has five endpoints. The API key stays on the server." |
| 7:30 | Show the architecture slide or Section 1.6 | Summarize the flow and the limitations. |
| 8:00 | Stop | Invite questions. |

### 5.3 What to tell the audience (key points)

1. The problem: spam, phishing, and too much time spent on email.
2. The idea: one AI inbox that filters, summarizes, replies and briefs.
3. The data: the Enron spam dataset from Kaggle plus SpamAssassin, 10,800 emails. Show the `data/` folder.
4. The model work: LoRA fine-tuning with AutoScientist, and the deployed Gemma model.
5. The architecture: browser, FastAPI backend, cloud model.
6. Security: the API key is only on the server, and `.env` is not in GitHub.
7. The limits, stated before they are asked (see Section 6).

### 5.4 If something fails during the demo

| Problem | Fix |
|---|---|
| Light says "Backend offline" | Run `uvicorn app:app --reload --port 8000` |
| "Model not found" | Check `ADAPTION_MODEL_ID` in `.env` and restart uvicorn |
| "Rate limited" or slow | Wait a few seconds and click again |
| "Adaption rejected the API key" | Check `ADAPTION_API_KEY` in `.env` |
| No internet | Use the screenshots or the recording |

---

## 6. Limitations (say them first)

1. The ML model was trained on emails from 2000 to 2005 (Enron and SpamAssassin). Modern spam and phishing look different, so real accuracy is likely lower than the 97.64% measured on that data.
2. The Mixtral fine-tuning experiment is not used by the app and has no measured accuracy. Its win rate (0.7464, target 0.90) is not accuracy.
3. Summaries, replies and briefings come from a base LLM through prompts and were only checked by hand.
4. Replies can contain invented details, so they must be reviewed.
5. Accounts are demo data. Real Gmail or Outlook would need OAuth and their APIs.
6. Every AI call costs Adaption credits and needs the internet.
7. The backend runs locally and allows all origins, which is acceptable for a demo but not for production.
8. The Enron fine-tuning data is small (1,942 rows) and almost all ham (1,907 ham, 35 spam). The Enron dataset's labels follow dates, so it was not used for the ML model.

## 7. Likely viva questions and answers

**Which ML algorithm did you use?**
TF-IDF feature extraction with a Multinomial Naive Bayes classifier. This is supervised learning on labeled emails. We chose Naive Bayes because it is simple, fast and works well for text.

**What is Naive Bayes?**
It uses Bayes' theorem: it estimates how likely each word is in spam and in ham emails from the training data, then multiplies those probabilities for all words in a new email and picks the more likely class. It is called "naive" because it assumes the words are independent of each other. That assumption is not true, but the method is fast, simple, needs little data, and works well for text.

**Why also use an LLM?**
Classification is a task for classic ML: it is fast, free and measurable. An LLM is used for tasks classic models cannot do, such as summarizing and writing replies.

**Why not the fine-tuned Mixtral model?**
It could not be hosted in the Adaption stack, it was trained on a weak dataset (35 spam examples), and the classic ML model is simpler and measurably accurate.

**What is LoRA?**
Instead of updating all model weights, LoRA trains small low-rank matrices added to the attention layers. It needs far less memory and time.

**What is the accuracy?**
97.64% on 2,160 held-out emails (precision 97.9%, recall 94.2% for spam). See Section 4.

**What is the win rate?**
Adaption's comparison score of the model's answers against a reference. 0.7464 means below the 0.90 target. It is not the same as accuracy.

**How do you keep the API key safe?**
It is stored in `.env` on the server side only, `.env` is in `.gitignore`, and the browser only talks to our backend.

**What happens if the model is wrong?**
Users can correct a label with Report spam or Not spam. The model can only answer spam or ham. Wrong answers are uncommon on the test data (51 of 2,160) but modern emails may differ.

**Is it a real email client?**
No. It works on pasted and sample emails. Connecting real accounts needs Gmail or Microsoft Graph APIs and OAuth, which is future work.

**How would you improve it?**
Train on newer and larger email data, use user corrections as new training data, and connect real mailboxes.

**Why is the project called OmniInbox?**
It brings several accounts into one inbox, as in the "OmniInbox AI" demo we used as the design reference.

---

## 8. Future work

- Evaluate on a held-out split and report accuracy, precision, recall, F1 and a confusion matrix.
- Deploy the fine-tuned adapter and compare it with base Gemma.
- Connect real accounts through Gmail or Microsoft Graph APIs.
- Retrain with users' spam corrections.
- Host the backend with authentication and restricted CORS.
