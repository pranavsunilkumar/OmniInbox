"""FastAPI backend for OmniInbox.

Spam detection uses a trained scikit-learn model (see train_ml_model.py) and does not call Adaption.
Summaries, replies and briefings use an LLM on Adaption. The Adaption API key lives only here (loaded from the environment).
Run with: uvicorn app:app --reload --port 8000
"""

import logging
import os

# import re  # unused now: only parse_label (the old LLM spam classifier) needed it

import adaption
from adaption import Adaption
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()
log = logging.getLogger("omniinbox")

# --- Unused: old LLM-based spam classifier (replaced by the Naive Bayes model below) ---
# PROMPT_TEMPLATE = (
#     "Classify the following email as either 'spam' or 'ham'. Respond with one word."
#     "\n\nSubject: {subject}\nMessage: {message}"
# )
# LABELS = {"spam", "ham"}

app = FastAPI(title="OmniInbox")

# Wide open so a local file:// page or any hosted frontend can call the API.
# No cookies or credentials are used. Restrict allow_origins when you deploy.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_client: Adaption | None = None


def get_client() -> Adaption:
    global _client
    if _client is None:
        if not os.getenv("ADAPTION_API_KEY"):
            raise HTTPException(503, "Server is missing ADAPTION_API_KEY. Set it in .env and restart.")
        _client = Adaption()
    return _client


class EmailIn(BaseModel):
    subject: str = Field(default="", max_length=1000)
    message: str = Field(min_length=1, max_length=20000)


class PredictionOut(BaseModel):
    prediction: str


# --- Unused: parsed the LLM's one-word spam/ham answer ---
# def parse_label(text: str) -> str:
#     """Normalize model output to 'spam' or 'ham'."""
#     words = re.findall(r"[a-z]+", text.strip().lower())
#     label = words[0] if words else ""
#     if label not in LABELS:
#         raise HTTPException(502, "The model returned an unexpected answer. Check that ADAPTION_MODEL_ID points to your trained stack.")
#     return label


@app.get("/health")
def health():
    return {"status": "ok"}


def ask_model(prompt: str) -> str:
    """Send one prompt to the Adaption stack and return its text answer."""
    model_id = os.getenv("ADAPTION_MODEL_ID")
    if not model_id:
        raise HTTPException(503, "Server is missing ADAPTION_MODEL_ID. Set it in .env and restart.")
    client = get_client()
    try:
        response = client.responses.create(model=model_id, input=prompt)
    except adaption.AuthenticationError:
        raise HTTPException(502, "Adaption rejected the API key. Check ADAPTION_API_KEY.")
    except adaption.NotFoundError:
        raise HTTPException(502, "Model not found. Check ADAPTION_MODEL_ID and that the stack is active.")
    except adaption.RateLimitError:
        raise HTTPException(429, "Rate limited by Adaption. Try again shortly.")
    except (adaption.APIConnectionError, adaption.APITimeoutError):
        raise HTTPException(504, "Could not reach Adaption. Try again.")
    except adaption.AdaptionError:
        log.exception("Adaption API call failed")
        raise HTTPException(502, "The request to the AI model failed.")
    return (response.output_text or "").strip()


def require_body(email: EmailIn) -> None:
    if not email.message.strip():
        raise HTTPException(422, "Email body must not be empty.")


ML_MODEL_FILE = "model/spam_model.joblib"
_ml_model = None


def get_ml_model():
    """Load the trained scikit-learn model once. Returns None if it has not been trained yet."""
    global _ml_model
    if _ml_model is None and os.path.exists(ML_MODEL_FILE):
        import joblib

        _ml_model = joblib.load(ML_MODEL_FILE)
    return _ml_model


@app.post("/classify", response_model=PredictionOut)
def classify(email: EmailIn):
    """Spam detection with the trained ML model (TF-IDF + Naive Bayes). No Adaption call."""
    require_body(email)
    model = get_ml_model()
    if model is None:
        raise HTTPException(503, "Spam model not found. Run: python train_ml_model.py")
    return {"prediction": str(model.predict([email.subject + "\n" + email.message])[0])}

    # --- Unused: old fallback that asked the Adaption LLM to classify the email ---
    # prompt = PROMPT_TEMPLATE.format(subject=email.subject, message=email.message)
    # return {"prediction": parse_label(ask_model(prompt))}


# ---------- Extra AI features (use the same stack through plain prompts) ----------

SUMMARY_PROMPT = (
    "Summarize the email below for a busy reader.\n"
    "Answer in exactly this format and nothing else:\n"
    "SUMMARY: <one or two sentences>\n"
    "ACTIONS:\n"
    "- <action the reader should take>\n"
    "Write 'ACTIONS: none' if no action is needed. List at most 3 actions.\n\n"
    "Subject: {subject}\nMessage: {message}"
)

REPLY_PROMPT = (
    "Write a short, polite reply to the email below on behalf of {me}.\n"
    "Return only the reply text: no subject line, no explanations, no placeholders in brackets.\n"
    "Keep it under 80 words.\n\n"
    "From: {sender}\nSubject: {subject}\nMessage: {message}"
)

BRIEFING_PROMPT = (
    "You are an email assistant. Write a short morning briefing for {me} about the emails below.\n"
    "Use plain text with these sections:\n"
    "OVERVIEW: two sentences about what came in.\n"
    "PRIORITY:\n- <the most important emails and what to do, at most 5>\n"
    "CAN WAIT:\n- <less important emails, at most 5>\n"
    "Do not invent emails that are not listed.\n\n"
    "{emails}"
)


class SummaryOut(BaseModel):
    summary: str
    actions: list[str]


class ReplyIn(EmailIn):
    sender: str = Field(default="", max_length=200)
    me: str = Field(default="", max_length=200)


class ReplyOut(BaseModel):
    reply: str


class BriefItem(BaseModel):
    sender: str = Field(default="", max_length=200)
    account: str = Field(default="", max_length=200)
    subject: str = Field(default="", max_length=1000)
    message: str = Field(default="", max_length=20000)


class BriefingIn(BaseModel):
    me: str = Field(default="", max_length=200)
    emails: list[BriefItem] = Field(min_length=1, max_length=30)


class BriefingOut(BaseModel):
    briefing: str


def parse_summary(text: str) -> SummaryOut:
    summary, actions, in_actions = "", [], False
    for raw in text.splitlines():
        line = raw.strip()
        upper = line.upper()
        if upper.startswith("SUMMARY:"):
            summary = line[8:].strip()
            in_actions = False
        elif upper.startswith("ACTIONS:"):
            in_actions = True
            rest = line[8:].strip()
            if rest and rest.lower() not in ("none", "none."):
                actions.append(rest.lstrip("-* ").strip())
        elif in_actions and line[:1] in "-*" and line[1:].strip():
            actions.append(line[1:].strip())
        elif not summary and line and not in_actions:
            summary = line
    return SummaryOut(summary=summary or text.strip()[:500], actions=actions[:3])


@app.post("/summarize", response_model=SummaryOut)
def summarize(email: EmailIn):
    require_body(email)
    text = ask_model(SUMMARY_PROMPT.format(subject=email.subject, message=email.message))
    return parse_summary(text)


@app.post("/reply", response_model=ReplyOut)
def reply(email: ReplyIn):
    require_body(email)
    prompt = REPLY_PROMPT.format(
        me=email.me or "the recipient",
        sender=email.sender or "unknown",
        subject=email.subject,
        message=email.message,
    )
    return {"reply": ask_model(prompt)}


@app.post("/briefing", response_model=BriefingOut)
def briefing(data: BriefingIn):
    lines = []
    for i, e in enumerate(data.emails, 1):
        body = " ".join(e.message.split())[:300]
        lines.append(f"{i}. [{e.account}] From {e.sender}: {e.subject} | {body}")
    prompt = BRIEFING_PROMPT.format(me=data.me or "the user", emails="\n".join(lines))
    return {"briefing": ask_model(prompt)}
