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

- **Enron Spam Data** from Kaggle (https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data).
- 33,716 emails in total (17,171 spam, 16,545 ham). Only 1,942 were used for training (see Section 2). Columns used: `Subject`, `Message`, and `Spam/Ham` (the label).
- Based on the real Enron company email corpus. Ham is real business email, and spam is collected spam.

### 1.6 How it works (architecture)

```
Browser (index.html)
   |  JSON over HTTP, localhost:8000
   v
FastAPI backend (app.py)   <- holds the secret API key, builds prompts, checks the answer
   |  Adaption Python SDK
   v
Adaption Inference Stack  ->  Gemma 4 31B Instruct (cloud)
```

1. The user opens an email or clicks a button in the page.
2. The page sends the subject and body to the backend.
3. The backend wraps them in a prompt, for example: "Classify the following email as either 'spam' or 'ham'. Respond with one word."
4. The model answers. The backend checks that the answer is exactly `spam` or `ham`, then sends it back.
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

## 2. The model: what was trained and what runs live

Be clear about both. Examiners often ask.

**Training (done):**
- Platform: Adaption AutoScientist.
- Base model: Mixtral-8x7B-Instruct.
- Method: instruction fine-tuning with LoRA.
- Data: 1,942 Enron emails (the earliest by date), each as "instruction + email -> spam or ham". Only 35 of them are spam, so the training set is very imbalanced.
- Best settings found: 2 epochs, learning rate 3e-5, LoRA rank 16, alpha 32, dropout 0.1, on the attention layers (q, k, v, o projections).
- Result: 3 of 3 iterations finished, best **win rate 0.7464** (target was 0.90).

**What the live app uses:**
- The fine-tuned Mixtral model could not be selected when creating the Inference Stack, because the stack only offered Adaption's base models.
- So the running app uses **Gemma 4 31B Instruct** with the same classification prompt (prompt-based, zero-shot).
- Summary, reply and briefing also use this same model through prompts.

Suggested wording: "We fine-tuned a model on the Enron dataset using Adaption AutoScientist. For deployment we used Gemma 4 31B with the same task prompt, because the fine-tuned adapter was not selectable in the hosting stack. The fine-tuned adapter is downloadable, so deploying it is future work."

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
16. **Renamed the project to OmniInbox** in the page, code and documents.
17. **Pushed to GitHub:** https://github.com/pranavsunilkumar/OmniInbox. Before pushing we checked that no API key was in any committed file.

---

## 4. Accuracy: what we have and what we do not

### 4.1 Honest summary

We have **no measured accuracy, precision, recall or F1** for this model. Do not quote a percentage that was not measured. What exists:

| Evidence | Value | What it means |
|---|---|---|
| Training win rate | 0.7464 (target 0.90) | Adaption's score comparing model answers against a reference. It is **not** accuracy |
| Manual tests on the live app | 5 of 5 correct | Tiny sample. It shows the app works, not how accurate it is on thousands of emails |

The 5 manual tests:

| Email | Expected | Result |
|---|---|---|
| "You WON a free prize!!!" | spam | spam |
| "Meeting tomorrow" | ham | ham |
| "Urgent: your account is suspended" (phishing) | spam | spam |
| "AIML mini project submission" (from professor) | ham | ham |
| "Weekly sync: dashboard demo on Thursday" | ham | ham |

### 4.2 What to say if asked "what is the accuracy?"

"We did not run a full evaluation on a held-out test set yet. The training run reached a win rate of 0.7464 against a 0.90 target, and our manual tests on five typical spam and normal emails were all correct. A proper evaluation with accuracy, precision, recall and F1 on a held-out split is our next step."

### 4.3 How to get a real number (recommended before the viva)

1. Download `enron_spam_data.csv` from Kaggle.
2. Randomly pick about 200 emails (100 spam, 100 ham).
3. Send each to `/classify` and compare with the true label.
4. Compute accuracy, precision, recall, F1, and the confusion matrix:

| | Predicted spam | Predicted ham |
|---|---|---|
| **Actual spam** | True positive | False negative |
| **Actual ham** | False positive | True negative |

200 requests use Adaption credits. Ask for an evaluation script if you want one. Report the result as measured on that sample only.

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
3. The data: the Enron spam dataset (33,716 emails), 1,942 used for training. Show the `data/` folder.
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

1. The live app uses base Gemma 4 31B with a prompt, not the fine-tuned model.
2. No formal accuracy test yet. The win rate is not accuracy, and 5 manual tests are a small sample.
3. The training win rate (0.7464) was below the 0.90 target.
4. Replies can contain invented details, so they must be reviewed.
5. Accounts are demo data. Real Gmail or Outlook would need OAuth and their APIs.
6. Every AI call costs Adaption credits and needs the internet.
7. The backend runs locally and allows all origins, which is acceptable for a demo but not for production.
8. The training data is small (1,942 rows) and almost all ham (1,907 ham, 35 spam), taken from the earliest emails by date. The model saw very few spam examples.

## 7. Likely viva questions and answers

**Why use an LLM instead of Naive Bayes or logistic regression?**
Classic models need hand-built features and only classify. An LLM understands context, handles phishing wording, and can also summarize and write replies with the same model. A classic model could be faster and cheaper for classification alone.

**What is LoRA?**
Instead of updating all model weights, LoRA trains small low-rank matrices added to the attention layers. It needs far less memory and time.

**Why does the app run Gemma and not your fine-tuned model?**
The hosting stack only listed base models, so the fine-tuned adapter could not be attached. The adapter can be downloaded for future deployment.

**What is the accuracy?**
See Section 4.2. Do not give a number we did not measure.

**What is the win rate?**
Adaption's comparison score of the model's answers against a reference. 0.7464 means below the 0.90 target. It is not the same as accuracy.

**How do you keep the API key safe?**
It is stored in `.env` on the server side only, `.env` is in `.gitignore`, and the browser only talks to our backend.

**What happens if the model gives a wrong or odd answer?**
The backend accepts only `spam` or `ham`. Anything else returns an error. Users can correct a label with Report spam or Not spam.

**Is it a real email client?**
No. It works on pasted and sample emails. Connecting real accounts needs Gmail or Microsoft Graph APIs and OAuth, which is future work.

**How would you improve it?**
Evaluate on a held-out test set, deploy the fine-tuned model, connect real mailboxes, and use user corrections as new training data.

**Why is the project called OmniInbox?**
It brings several accounts into one inbox, as in the "OmniInbox AI" demo we used as the design reference.

---

## 8. Future work

- Evaluate on a held-out split and report accuracy, precision, recall, F1 and a confusion matrix.
- Deploy the fine-tuned adapter and compare it with base Gemma.
- Connect real accounts through Gmail or Microsoft Graph APIs.
- Retrain with users' spam corrections.
- Host the backend with authentication and restricted CORS.
