# Emotion Cause Detection in Conversations

> NLP final project, option #9: emotion cause detection. Dataset: RECCON (DailyDialog). Two systems compared: a **pipeline** and a **joint** model.

## 1. Overview

People's emotions in a conversation usually have a reason. When someone says *"You did what?!"* in anger, the anger comes from something said earlier, for example *"I broke your phone."* **Emotion cause detection** asks a model to find, for every emotional utterance, (1) which emotion is expressed and (2) which utterance(s) in the conversation caused it. This is useful for empathetic dialogue systems and mental-health chatbots, because they need to understand *why* a user feels something before they can respond. It also helps with customer-support analytics and other cases that need explainable emotion analysis.

We use RECCON (Poria et al., 2021), built on top of DailyDialog. Every non-neutral utterance there is annotated with the utterances that cause its emotion. We frame the task as **emotion-cause pair extraction at the utterance level**. For each utterance *t*, the system predicts an emotion. If that emotion is not neutral, every utterance *c ≤ t* (the utterance itself included) is a candidate cause, and the system decides for each one whether it is a cause. The output is a set of *(utterance, emotion, cause utterance)* pairs.

We compare two approaches. The **pipeline** has two separately fine-tuned RoBERTa models: an emotion classifier, and a cause classifier that takes the predicted emotion as input. The **joint** model is one multi-task RoBERTa with an emotion head and a cause head trained together. It needs no emotion as input, so errors cannot propagate from one step to the next. We compare both against two non-neural baselines: a position rule and TF-IDF + logistic regression.

Evaluation covers emotion F1, cause F1, pair F1 (end-to-end), cause F1 per target–cause distance (position-weighted), and paired bootstrap significance tests. We also run four ablations and categorise 100+ errors by hand.

## 2. Installation

Prerequisites: Python 3.9+, and a CUDA GPU for training transformers (Google Colab's free T4 is enough). The baselines, tests and demo run on CPU.

```bash
git clone <your-repo-url> emotion-cause-project && cd emotion-cause-project
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python -m pytest -q tests                              # 16 tests, < 10 s
```

## 3. Dataset

* **Source:** RECCON, <https://github.com/declare-lab/RECCON>. We use the original annotation files `data/original_annotation/dailydialog_{train,valid,test}.json`, copied to `data/raw/`. To download them again: `git clone https://github.com/declare-lab/RECCON && cp RECCON/data/original_annotation/dailydialog_*.json data/raw/`.
* **Statistics** (from `notebooks/exploration.ipynb`):

| split | dialogues | utterances | non-neutral | candidate pairs | positive pairs |
|---|---|---|---|---|---|
| train | 834 | 8,206 | 4,562 | 27,673 | 7,027 (25.4%) |
| valid | 47 | 493 | 200 | 1,166 | 328 (28.1%) |
| test | 225 | 2,405 | 1,099 | 7,097 | 1,767 (24.9%) |

* Emotions are very imbalanced. Neutral makes up 44% of the train set and happiness 43%, while fear has only 45 utterances. For this reason we report weighted F1 without neutral and macro F1. The TF-IDF baselines use balanced class weights; the RoBERTa emotion classifier is trained without class weighting, and the cause / joint models give the positive (cause) class a loss weight of 2.0.
* Cause distance in train: 37% of causes are the utterance itself, 31% the previous turn, 13% two turns back, and 19% three or more turns back.
* **Preprocessing** (`src/preprocessing.py`, run with `python -m src.preprocessing` to write `data/processed/*.jsonl`):
  * Emotion labels are normalised: typos and synonyms such as `happines` and `sad` are mapped to the 7 classes.
  * Causes marked `b` are dropped (cause outside the conversation, ~5% of annotations), and so are the 2 causes that come *after* the target.
  * Pairs are built: for every non-neutral target at turn *t*, every turn 1..*t* is a candidate. Each pair also gets a context window of 5 turns ending at the target.

## 4. Model Architecture

| system | components |
|---|---|
| Position baseline | rule: *c* is a cause iff *t − c ≤ k*; *k* tuned on valid (k = 1) |
| TF-IDF + LR | emotion: TF-IDF 1–2 grams + LR; cause: TF-IDF(target) ⊕ TF-IDF(candidate) ⊕ distance / speaker / emotion features + LR |
| **Pipeline** | `EmotionClassifier`: RoBERTa(utterance, previous 3 turns) → 7 classes; `CauseClassifier`: RoBERTa(`"<emotion>: target"`, `"candidate </s> context"`) → cause / not cause |
| **Joint** | `JointEmotionCauseModel`: RoBERTa(`target`, `candidate </s> context`) → emotion head + cause head; loss = CE_cause + λ·CE_emotion. The emotion is read from the self pair (*c = t*). Neutral utterances are trained with their self pair only. |

All transformers use the `<s>` representation, dropout 0.1, and a linear head (`models/advanced.py`).

**Hyper-parameters** (`configs/config.yaml`): roberta-base, lr 2e-5, batch 16, 3 epochs, linear warm-up 10%, max length 256, fp16, positive-class weight 2.0, threshold 0.5. The best epoch is selected on validation. The decision threshold was tuned on validation (0.20–0.80, best = 0.50), and the best epoch of each model is selected on validation (see `notebooks/analysis.ipynb`, report §5.4).

## 5. Training

```bash
python -m src.training --task baselines        # CPU, ~15 s
python -m src.training --task emotion          # pipeline step 1  (~4 min on T4)
python -m src.training --task cause            # pipeline step 2  (~12 min)
python -m src.training --task joint            # joint model      (~14 min)
python -m src.inference --pipeline outputs/default_emotion outputs/default_cause \
                        --joint outputs/default_joint        # end-to-end pair F1 + bootstrap
```

Any config value can be overridden, e.g. `--set use_context=false --set run_name=abl_no_context`. The whole Colab workflow, ablations included, is in `notebooks/colab_train.ipynb`. Seeds are fixed (`seed: 42`).

## 6. Evaluation

| metric | why |
|---|---|
| Emotion weighted F1 (without neutral), macro F1 | the standard RECCON/ECPE measure; neutral dominates and has no cause |
| Cause P / R / F1 (positive class) | candidates are 75% negative, so accuracy would be misleading |
| Pair F1 | end-to-end: a pair is correct only if the emotion **and** the cause are correct |
| Cause F1 by distance (0, 1, 2, 3+) and position-weighted F1 | long-distance causes are rare and hard; the weighted score gives them more weight (w = 1..4) |
| Paired bootstrap (1,000 samples, 95% CI, p-value) | significance of the differences between systems |

**Results on the test set** (`outputs/*/metrics.json`, `outputs/end_to_end.json`):

| system | emotion wF1 (no neutral) | cause F1 | cause F1 d≥3 | pos-weighted F1 | pair F1 |
|---|---|---|---|---|---|
| Position baseline (k=1) | 0.543* | 0.636 | 0.000 | 0.219 | 0.355 |
| TF-IDF + LR | 0.543 | 0.655 | 0.197 | 0.439 | 0.364 |
| Pipeline (RoBERTa) | 0.630 | **0.681**† | **0.271** | **0.492** | 0.450 |
| Joint (RoBERTa) | **0.642** | 0.649 | 0.267 | 0.486 | **0.477** |

\*The position baseline uses the TF-IDF emotion classifier. †The pipeline cause model receives the gold emotion in this cause-level evaluation; pair F1 is end-to-end with predicted emotions. **Joint vs pipeline pair F1: +0.027, 95% CI [0.012, 0.044], p = 0.002** (dialogue-level paired bootstrap).

**Ablations** (cause F1 on the same 7,097 gold-emotion test pairs; Δ relative to the full model of the same family, paired bootstrap):

| run | change | cause F1 | Δ | 95% CI | p |
|---|---|---|---|---|---|
| default_cause | full pipeline cause model | 0.681 | – | – | – |
| abl_no_context | no dialogue context | 0.575 | −0.106 | [−0.125, −0.090] | < 0.001 |
| abl_no_emotion | emotion removed from the cause input | 0.685 | +0.004 | [−0.007, 0.015] | 0.76 |
| default_joint | full joint model (λ = 1) | 0.649 | – | – | – |
| abl_no_emo_loss | joint model with λ = 0 | 0.652 | +0.003 | [−0.013, 0.018] | 0.64 |

Removing context hurts most, almost entirely at distance 1 (0.753 → 0.563). Emotion information, as input or as an auxiliary loss, does not significantly change cause F1. Error analysis (120 manually categorised errors) is in `outputs/error_analysis.csv` and report §6.

## 7. Demo

```bash
python app.py                 # joint model if outputs/default_joint exists
MODEL=pipeline python app.py  # pipeline
MODEL=baseline python app.py  # TF-IDF baseline, no checkpoint needed
```

Open <http://localhost:7860> and type a dialogue, one `Speaker: text` per line, or click an example. The demo highlights each utterance's emotion and its causes, lists the emotion-cause pairs with confidence scores, and shows inference time and model size. It rejects empty or overly long inputs with an error message.

## 8. Docker

```bash
docker build -t emotion-cause .
docker run -p 7860:7860 emotion-cause                    # demo on http://localhost:7860
docker run -e MODEL=baseline -p 7860:7860 emotion-cause  # without trained checkpoints
docker run emotion-cause python -m pytest -q tests       # run the tests in the container
```

Put the trained `outputs/default_*` folders in the project before `docker build` so they are copied into the image.

## 9. Project Structure

```
├── data/
│   ├── raw/                  RECCON DailyDialog JSON (train/valid/test)
│   ├── processed/            jsonl written by src/preprocessing.py
│   └── scripts/              make_tiny_model.py (offline smoke tests)
├── models/
│   ├── baseline.py           position rule, TF-IDF + LR
│   ├── advanced.py           EmotionClassifier, CauseClassifier, JointEmotionCauseModel
│   └── utils.py              seeding, config, model size
├── src/
│   ├── preprocessing.py      loading, normalisation, pair construction
│   ├── training.py           training loop + CLI, baselines
│   ├── evaluation.py         metrics, bootstrap, error tags
│   └── inference.py          pipeline / joint / baseline predictors, end-to-end eval
├── notebooks/
│   ├── exploration.ipynb     dataset statistics and plots
│   ├── analysis.ipynb        results tables, significance, threshold tuning, error analysis
│   └── colab_train.ipynb     all training runs on Colab
├── configs/config.yaml
├── tests/test_model.py
├── app.py                    Gradio demo
├── Dockerfile
├── requirements.txt
├── README.md
└── report.pdf
```

## 10. Future Work

* Span-level cause extraction (RECCON subtask 1, framed as QA) on top of utterance-level causes.
* Speaker-aware or graph-based dialogue encoders for long-distance causes.
* Data augmentation for the rare emotions (fear, disgust), and cross-domain evaluation on RECCON-IEMOCAP.
* Larger encoders (roberta-large, DeBERTa-v3) and calibration of the cause threshold per emotion.

## 11. References

See `report.pdf` for the full list. Key papers:
1. Poria, S. et al. (2021). Recognizing Emotion Cause in Conversations. *Cognitive Computation*.
2. Xia, R. & Ding, Z. (2019). Emotion-Cause Pair Extraction: A New Task to Emotion Analysis in Texts. *ACL*.
3. Gui, L. et al. (2016). Event-Driven Emotion Cause Extraction with Corpus Construction. *EMNLP*.
4. Li, Y. et al. (2017). DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset. *IJCNLP*.
5. Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.
6. Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. *EMNLP*.

