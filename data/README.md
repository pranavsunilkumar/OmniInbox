# Data and algorithm used in OmniInbox

Everything the model was trained and tested on, in one place. Regenerate it any time with `python download_data.py`.

## Files

| File | Rows | What it is |
|---|---|---|
| `enron_spam_data.csv` | 33,716 | The full original dataset from Kaggle (17,171 spam, 16,545 ham). Columns: Message ID, Subject, Message, Spam/Ham, Date |
| `adapted_training_data.csv` | 1,942 | **The training data.** The rows Adaption actually trained on (see "Training data" below) |
| `test_set.csv` | 200 | **The testing data.** 100 spam and 100 ham emails picked at random (seed 42) from the original data, none of which appear in the training data |
| `training_run.json` | 1 run | **The algorithm and results.** Model, method, hyperparameters and scores from the training run |

The trained model itself (a LoRA adapter, about 49 MB) is the `adaption_mixtral_8x7b_..._522ba5c5.tar.zst` file in the project folder.

## Source

Enron Spam Data on Kaggle: https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data

## Algorithm

| Item | Value |
|---|---|
| Task | Text classification, spam or ham, framed as instruction following |
| Base model | Mixtral-8x7B-Instruct-v0.1 (a mixture-of-experts transformer LLM) |
| Training method | Supervised instruction fine-tuning with **LoRA** (Low-Rank Adaptation) |
| LoRA settings | rank 16, alpha 32, dropout 0.1, on the q, k, v and o attention projections |
| Optimizer settings | learning rate 3e-5, cosine schedule, warmup ratio 0.07, 2 epochs, weight decay 0.01, max grad norm 1.0 |
| Tuning | Adaption AutoScientist ran 3 iterations and picked these settings automatically |
| Training example format | Prompt: `Classify the following email as either 'spam' or 'ham'. Respond with one word.` + Subject + Message. Target: `spam` or `ham` |
| Score | Best win rate 0.7464 (target 0.90). This is Adaption's comparison score, not accuracy |

All numbers are in `training_run.json`.

## Training data: what is really in it

- `train_model.py` ran with `--max-rows 2000`. After removing duplicates this left **1,942 rows**, not the full 33,716.
- The rows are the **earliest emails by date** (10 Dec 1999 to 8 Nov 2000), not a random sample.
- Target labels in the training data: **1,907 ham and only 35 spam** (about 1.8% spam). The original dataset is about 51% spam.
- The 35 spam rows are golf-course promotion emails. In the original file they are labeled `ham`, and Adaption's adaptation step changed their target to `spam`.

So the model saw almost no spam examples. It is a weak training set for spam detection.

## Testing data

`test_set.csv` is balanced (100 spam, 100 ham) and does not overlap with the training data. It has been prepared but **no accuracy has been measured on it yet**. Running the 200 emails through the model uses Adaption credits.

## What the live app uses

The Inference Stack could not host the trained Mixtral adapter, so the running app uses Gemma 4 31B Instruct with the same prompt. The trained adapter has not been evaluated or deployed.
