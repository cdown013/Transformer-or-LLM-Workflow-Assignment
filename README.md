# Wine GPT: a decoder-only transformer trained from scratch (Foster Ch.9, Option A)

Word-level GPT on the Kaggle wine-reviews corpus. The model, mask, block and
sampling routine follow David Foster, *Generative Deep Learning* (2nd ed.),
O'Reilly, 2023, Chapter 9, notebook `09_transformer/gpt`.

## What is here

| Path | What it is |
|---|---|
| `gpt_transformer.py` | Data loading, vectorisation, causal mask, block, model, sampling, attention helpers |
| `run_train.py` | Staged training run and artefact generation |
| `gpt_transformer_assignment.ipynb` | Submitted notebook, all 23 cells executed with figures |
| `WRITEUP.pdf` | 2-page write-up |
| `scripts/build_notebook.py` | Regenerates the notebook from plain-text cell sources |
| `scripts/build_report.py` | Regenerates the PDF from the run artefacts |
| `scripts/course_data.py` | Reads artefacts, including the Module 4 LSTM baseline |
| `scripts/writeup_text.py` | The reflection paragraph, shared by notebook and PDF |
| `data/winemag-data-130k-v2.json` | Wine reviews, 129,971 records (79 MB) |
| `artifacts/` | Loss history and curve, samples, temperature report, attention, metrics, log |
| `models/gpt.weights.h5`, `models/vocab.json` | Trained weights and vocabulary |

## Reproduce

```bash
# 1. Dataset (Kaggle, anonymous download, no credentials needed)
curl -L -o wine.zip https://www.kaggle.com/api/v1/datasets/download/zynicide/wine-reviews
unzip -o wine.zip winemag-data-130k-v2.json -d data/

# 2. Environment: TensorFlow 2.21, Keras 3, Python 3.13
python -m pip install -r requirements.txt

# 3. Train and write artefacts (two ~14 min stages, then finalise)
python run_train.py --epochs 1
python run_train.py --epochs 1 --resume
# or all at once: python run_train.py

# 4. Build and execute the notebook, then the PDF
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace gpt_transformer_assignment.ipynb
python scripts/build_report.py
```

Training is staged because a single long foreground run is fragile: each stage
appends one row to `artifacts/history.csv` and saves weights, so a dropped
session costs one epoch rather than the run.

## Run configuration

| Setting | Value |
|---|---:|
| Corpus | 129,907 usable reviews, `wine review : country : province : variety : description` |
| Vocabulary | 10,000 word tokens, lowercased, fit on the training split only |
| Max length | 80 tokens (+1 for the shifted target) |
| Embedding / key / feed-forward dims | 256 / 256 / 256 |
| Heads / blocks | 2 / 1 |
| Output | `Dense(10000, softmax)` |
| Parameters | 5,809,168 |
| Loss | sparse categorical cross-entropy |
| Optimiser | Adam, default learning rate |
| Batch size | 32 |
| Epochs | 2 (Foster uses 5; see below) |
| Held-out split | 20%, 812 batches never trained on |
| Seed | 42 |
| Hardware | Apple silicon CPU, no Metal |
| Wall clock | 833 s + 1217 s (the second epoch shared the CPU with a duplicate process) |

Two deviations from Foster's notebook, both deliberate:

1. **A real validation split.** Foster sets `VALIDATION_SPLIT = 0.2` but never
   splits the data, so his notebook reports no held-out number. This run holds
   out 20% of the batches and logs `val_loss` per epoch.
2. **Two epochs, not five.** The assignment's compute note allows 1-3 hours, but
   129,907 reviews × 80 tokens supersedes that: one epoch took 14 minutes and
   held-out loss was still falling steeply, so a third epoch would have produced
   a nicer curve and a worse write-up deadline. The notebook and PDF say
   "2 epochs" wherever the number appears, and the loss curve shows the run is
   underfit rather than converged.

## Outputs

- `artifacts/history.csv` — epoch, loss, val_loss, wall-clock seconds
- `artifacts/loss_curve.png` — train and held-out loss against the `log(10000) = 9.21` floor
- `artifacts/samples.json` — full 80-token passages at T = 0.5, 1.0, 1.5 with per-token probabilities
- `artifacts/temperature_report.csv` — mean chosen-word probability and unique-token ratio per temperature
- `artifacts/attention.json`, `artifacts/attention_heads.png` — per-head weights for one 22-token sequence
- `artifacts/metrics.json` — environment, parameters, timings, final losses, truncation share
- `artifacts/train.log` — one generated sample per epoch

## The finding

Loss fell from 2.27 to 1.97 nats in two epochs with held-out loss at 1.87, far
below the 9.21 uniform-guess floor, and no validation upturn: the run is limited
by epochs, not by data. The temperature sweep is the clearest result — mean
probability of the chosen word goes 0.60 → 0.42 → 0.14 from T = 0.5 to T = 1.5
while the unique-token ratio climbs 0.61 → 0.70 → 0.86, a wider swing than the
Module 4 LSTM managed (0.47 → 0.34 and 0.38 → 0.73). The attention figure says
why the model is good at format and bad at discourse: head 1 spends 44% of its
mass on the first three tokens (`wine review :`) as a direct edge, head 2 spends
28% of its mass exactly one token back, and neither head reaches across the
sentence. Numbers and quoted passages are in `WRITEUP.pdf`.

## Citation

Foster, David. *Generative Deep Learning: Teaching Machines to Paint, Write,
Compose, and Play*. 2nd ed., O'Reilly Media, 2023. Chapter 9.
Code adapted from
[`davidADSP/Generative_Deep_Learning_2nd_Edition`](https://github.com/davidADSP/Generative_Deep_Learning_2nd_Edition/tree/main/notebooks/09_transformer/gpt),
notebook `09_transformer/gpt`. Architecture: Vaswani et al., "Attention Is All
You Need", NeurIPS 2017. Corpus: Kaggle `zynicide/wine-reviews`.
