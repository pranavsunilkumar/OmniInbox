# OmniInbox: Project Context for the Report

AIML mini project (5th semester). This document describes what was built, how it works, what was tested, and its limits. It contains no API keys or secrets.

## 1. Project summary

OmniInbox is a Gmail-style web inbox that uses a large language model (LLM) to:

1. Classify each email as **spam** or **ham** (legitimate) and sort spam into a Spam folder.
2. Summarize an email and list action items.
3. Draft a suggested reply.
4. Write a daily briefing across several (demo) email accounts.

The model runs in the cloud on the **Adaption Labs** platform (adaptionlabs.ai). A small Python backend (FastAPI) calls the model, and a single HTML page is the user interface.

## 2. Problem statement

Spam and phishing emails waste time and can steal credentials or money. Users with several email accounts also spend time reading and replying. The project shows how an LLM can filter spam and reduce reading and writing effort in one interface.

## 3. Dataset

| Item | Value |
|---|---|
| Name | Enron Spam Data |
| Source | Kaggle, https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data |
| File | `enron_spam_data.csv` |
| Columns used | `Subject`, `Message` (input), `Spam/Ham` (label) |
| Rows imported | 33,716 emails (17,171 spam, 16,545 ham) |
| Rows trained on | **1,942** (first 2,000 by date after deduplication; 1,907 ham and 35 spam). See `data/README.md` |

The dataset comes from the Enron email corpus, with real company emails as ham and collected spam emails.

## 4. Method

### 4.1 Training pipeline (`train_model.py`)

Training used the Adaption Python SDK (`adaption` package, version 0.21.0). All steps ran on Adaption's servers.

1. **Import:** the dataset was imported directly from Kaggle into Adaption (Kaggle credentials were registered in the Adaption account).
2. **Adapt (data preparation):** each row became an instruction example:
   - Prompt: `Classify the following email as either 'spam' or 'ham'. Respond with one word.`
   - Context: the email's Subject and Message.
   - Completion (target): the `Spam/Ham` label.
   - Recipes: deduplication on; prompt rephrasing and reasoning traces off, so the training prompt matches the prompt the app sends.
   - Output style: "Answer with exactly one lowercase word: spam or ham."
   - Estimated cost: 20 credits. The run used `--max-rows 2000`, which left 1,942 rows after deduplication.
3. **Training (AutoScientist):** Adaption's automated fine-tuning service chose the training setup and ran the experiments.

### 4.2 Training result

| Item | Value |
|---|---|
| Experiment ID | `522ba5c5-82f7-49a2-ace7-e8fd14eb0a40` |
| Base model | `mistralai/Mixtral-8x7B-Instruct-v0.1` |
| Method | Instruction tuning with LoRA |
| Status | Succeeded (about 62 minutes, 25 Dec 2026, 06:09 to 07:11 UTC) |
| Iterations | 3 of 3 |
| Score metric | Win rate (target 0.90) |
| Best win rate | **0.7464** |
| Adapter download | Available |

Best hyperparameters found:

| Hyperparameter | Value |
|---|---|
| Training type | LoRA |
| Epochs | 2 |
| Learning rate | 3e-5 (cosine schedule, warmup ratio 0.07, min LR ratio 0.1) |
| Batch size | max |
| LoRA rank / alpha / dropout | 16 / 32 / 0.1 |
| Trainable modules | q_proj, k_proj, v_proj, o_proj |
| Weight decay | 0.01 |
| Max grad norm | 1.0 |

Note: win rate is Adaption's comparison score against a reference. It is **not** classification accuracy.

### 4.3 Deployment

The trained Mixtral adapter was not offered in the Inference Stack model list. The deployed stack (`stack/gemma-4-31b-it-1`) therefore runs the **base model Gemma 4 31B Instruct**, and does spam classification through the same prompt used in training (prompt-based, zero-shot classification).

## 5. System architecture

```
Browser (index.html)
   |  HTTP JSON (localhost:8000)
   v
FastAPI backend (app.py)  -- holds the API key, builds prompts, checks answers
   |  Adaption SDK: client.responses.create(model=stack, input=prompt)
   v
Adaption Inference Stack (Gemma 4 31B Instruct)
```

- The API key stays on the backend in a `.env` file and never reaches the browser.
- The page stores the inbox in the browser's localStorage.

### Backend endpoints (`app.py`)

| Endpoint | Input | Output | Purpose |
|---|---|---|---|
| `GET /health` | none | `{"status":"ok"}` | Backend status check |
| `POST /classify` | subject, message | `{"prediction":"spam" or "ham"}` | Spam detection |
| `POST /summarize` | subject, message | summary text and up to 3 actions | Email summary |
| `POST /reply` | subject, message, sender, recipient name | reply text | Reply draft |
| `POST /briefing` | up to 30 emails with sender and account | briefing text | Daily briefing |

The backend validates input sizes (subject up to 1,000 characters, body up to 20,000), checks that the model's answer is exactly `spam` or `ham`, and turns API failures (wrong key, model not found, rate limit, timeout) into clear error messages.

## 6. User interface (`index.html`)

Gmail-style layout, inspired by the "OmniInbox AI" demo:

- Top bar with search and a backend status light (Model online / Backend offline).
- Sidebar: **Check an email** button, folders (Inbox, Starred, Spam, All mail), and an **Accounts** filter.
- Email list with account tag, spam/safe label, and time.
- Reading view with a "Why is this message in spam?" banner, **Report spam / Not spam** (with Undo), re-check, star, and delete.
- **Summarize** and **Suggest reply** buttons (Copy and Regenerate).
- **Daily briefing** popup with counts (emails, unread, spam filtered, per account) and the AI briefing.
- Compose window to paste any email, choose the receiving account, and classify it.

Multiple accounts are a demo: three sample accounts (`pranav@college.edu`, `pranav.m@gmail.com`, `pranav@internship.io`) with 8 sample emails. No real mailbox is connected.

## 7. Testing done

Manual tests against the live stack:

| Input | Expected | Result |
|---|---|---|
| "You WON a free prize!!!" / "Click here to claim your free money now" | spam | spam |
| "Meeting tomorrow" / "Can we move the project review to 3pm? Thanks." | ham | ham |
| Phishing: "Urgent: your account is suspended" (asks for password and card) | spam | spam |
| Professor's notice: "AIML mini project submission" | ham | ham |
| Work email: "Weekly sync: dashboard demo on Thursday" | ham | ham |

- **Summary** of the work email: correct, with 3 correct action items (prepare demo, send slides by Wednesday, report if blocked on API access).
- **Reply:** polite and on topic, but it added a fact not in the email ("I currently have the necessary API access").
- **Briefing** for 3 emails: correctly put the demo and project deadline under Priority, and the lunch invite under Can wait.

No formal accuracy, precision, recall or F1 evaluation on a held-out test set was done.

## 8. Limitations

- The live app uses the base Gemma model with a prompt, not the fine-tuned Mixtral model, because the trained adapter could not be selected in the Inference Stack.
- Only a handful of manual tests were run. There are no accuracy, precision, recall or F1 numbers.
- The training win rate (0.7464) stayed below the 0.90 target.
- The training data is small (1,942 rows) and almost all ham (1,907 ham, 35 spam), taken from the earliest emails by date. The model saw very few spam examples.
- Generated replies can contain invented details and must be checked before sending.
- Accounts are demo data; real Gmail or Outlook would need OAuth and the providers' mail APIs.
- Each model call costs Adaption credits. Summaries, replies and briefings run only on button clicks.
- The backend runs locally and allows requests from any origin (CORS `*`), which is fine for a demo but must be restricted before hosting.

## 9. Possible future work

- Evaluate on a held-out split of the Enron data and report accuracy, precision, recall, F1 and a confusion matrix.
- Deploy the fine-tuned adapter (download it, or ask Adaption how to serve it) and compare it with the base model.
- Connect real accounts with Gmail or Microsoft Graph APIs.
- Use the user's "Report spam / Not spam" corrections as new training data.
- Host the backend with authentication and restricted CORS.

## 10. Tools and technologies

| Area | Tools |
|---|---|
| Language | Python 3.14, JavaScript, HTML, CSS |
| Backend | FastAPI, Uvicorn, Pydantic, python-dotenv |
| AI platform | Adaption Labs (dataset import, adaptation, AutoScientist fine-tuning, Inference Stacks) |
| Models | Mixtral-8x7B-Instruct (fine-tuned with LoRA), Gemma 4 31B Instruct (deployed) |
| Dataset | Enron Spam Data (Kaggle) |

## 11. Files

| File | Purpose |
|---|---|
| `train_model.py` | Imports the dataset, adapts it, and starts training |
| `app.py` | FastAPI backend with the 5 endpoints |
| `index.html` | Gmail-style user interface |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for the API key and model ID (the real `.env` is not shared) |
| `.gitignore` | Keeps `.env`, `.venv`, `keys.txt` and `kaggle.json` out of version control |

## 12. How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then set ADAPTION_API_KEY and ADAPTION_MODEL_ID
uvicorn app:app --reload --port 8000
```

Then open `index.html` in a browser.
