# Archive: Adaption Mixtral fine-tuning experiment

These files are **not used by the app or by the Naive Bayes spam model**. They are kept to show the earlier experiment: fine-tuning Mixtral-8x7B with LoRA on Adaption Labs, using the Enron spam data.

| File | What it is |
|---|---|
| `train_model.py` | Imports the Enron dataset, adapts it and starts Adaption AutoScientist training. `--show-results` prints the data, algorithm and scores of the finished run |
| `download_data.py` | Downloads the Enron data, the training data and the run details into `data/` |
| `data/enron_spam_data.csv` | Original Enron dataset, 33,716 emails (not on GitHub) |
| `data/adapted_training_data.csv` | The 1,942 rows Adaption trained on (1,907 ham, 35 spam) |
| `data/test_set.csv` | 200 emails (100 spam, 100 ham) not used in training |
| `data/training_run.json` | Algorithm settings and scores of the run |
| `adaption_mixtral_...tar.zst` | The trained LoRA adapter (not on GitHub) |

Run the scripts from inside this folder:

```powershell
cd archive
python train_model.py --show-results
```

Results: best win rate 0.7464 (target 0.90). Win rate is Adaption's comparison score, not accuracy. The Enron labels follow dates, which is why the project's spam model uses the SpamAssassin corpus instead (see `../data/README.md`).
