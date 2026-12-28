# OmniInbox

OmniInbox is a small Gmail-style web app that labels an email as **spam** or **ham**. A model is trained on the Enron Spam dataset with [Adaption](https://adaptionlabs.ai), and a FastAPI backend serves it to a single-page frontend.

```
index.html  --POST /classify-->  app.py (FastAPI)  --Responses API-->  your trained Adaption model
```

The dataset is imported by Adaption's servers directly from Kaggle. Nothing is downloaded locally, and the API key stays in the backend.

## 1. Accounts and keys

1. Create an `ADAPTION_API_KEY` in the Adaption dashboard: <https://adaptionlabs.ai> (API keys settings).
2. Create a Kaggle API token (Kaggle → Settings → API → Create New Token). This gives you a `kaggle.json` with your username and key.
3. Register those Kaggle credentials in the Adaption **API keys settings**. Adaption performs the import on its own servers, so it reads the credentials from your Adaption account. A local `~/.kaggle/kaggle.json` is not used by this project, but keep a copy there if you use Kaggle tools elsewhere.

## 2. Install and configure

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then edit .env and paste your ADAPTION_API_KEY
```

## 3. Train the model

```bash
python train_model.py                  # full dataset (~33k emails)
python train_model.py --max-rows 2000  # cheaper trial run
```

The script prints an estimated credit cost, imports the data, adapts it, and starts training. It then prints an `experiment_id`. Training runs in the cloud and can take a while.

When the run has succeeded:

1. Open <https://adaptionlabs.ai/app/inference-stacks> and create an **Inference Stack**.
2. Select the trained model from your experiment.
3. Copy the stack's model ID (for example `stack/email-spam-classifier`) into `ADAPTION_MODEL_ID` in `.env`.

Before relying on the model, test a few known spam and non-spam emails in the web page. The script sets `prompt_rephrase` and `reasoning_traces` to off during adaptation so training prompts match the ones the app sends and answers stay one word.

## 4. Run the app

```bash
uvicorn app:app --reload --port 8000
```

Then open `index.html` in your browser, fill in a subject and body, and click **Classify Email**.

If you host the backend elsewhere, change `API_URL` at the top of the script in `index.html`, and restrict `allow_origins` in `app.py`.

## API

`POST /classify` with `{"subject": "...", "message": "..."}` returns `{"prediction": "spam"}` or `{"prediction": "ham"}`.

Errors return `{"detail": "..."}` with status 503 (missing `ADAPTION_API_KEY` or `ADAPTION_MODEL_ID`), 429 (rate limited), 502 (Adaption rejected the request or the model gave an unexpected answer) or 504 (Adaption unreachable).
