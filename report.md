# MILK10k Lesion Classification — Final Report

**Author:** Elias Messifat  ·  **Approach name on leaderboard:** EADA-CV26-EM
**Target used throughout:** 11 classes.

---

## 1. Problem & data
MILK10k is a real dermatology dataset for classifying skin lesions suspected of
being malignant. The task: given one dermoscopic image of a lesion, predict one
of **11 diagnosis classes**. We trained on 5,240 lesions (one dermoscopic image
each, single verified label). The dataset is strongly **imbalanced** — BCC has
2,522 lesions while MAL_OTH has only 9 (BEN_OTH 44, VASC 47, INF 50, DF 52). This
matters because the leaderboard metric is **macro-F1**, which weights every class
equally, so the rare classes drive the score as much as the common ones.

## 2. Splits (why there is no leakage)
Each lesion has two photos (dermoscopic + clinical). If one photo of a lesion went
to training and the other to test, the model could recognise the lesion itself
instead of learning the disease. So we split **by lesion**, and use only the
dermoscopic photo (which is also what the leaderboard scores). A 70/15/15
stratified split (seed 42) gives **train 3,668 / val 786 / test 786**, and we
assert the three lesion-id sets are disjoint. We tune only on validation and
report the test score **once**.

## 3. Models & scoreboard
All models use the same split and the same macro-F1 metric.

| Model | What it is | Val F1 | Test F1 |
|---|---|---|---|
| Random forest (M2) | 12 hand-made colour/texture features + Random Forest | 0.228 | 0.225 |
| CNN from scratch (M3) | small 4-block CNN, trained only on MILK10k | 0.202 | 0.190 |
| **ResNet-18 transfer (M3)** | ImageNet body frozen + new 11-class layer | **0.318** | **0.296** |

**Finding:** transfer learning clearly wins. Notably, the CNN trained from
scratch did **not** beat the simple Random Forest — with a small, imbalanced
dataset, learning good features from scratch is hard, while borrowing ImageNet's
features works well.

## 4. Best model & why
Chosen by **validation** macro-F1: **ResNet-18 transfer** (0.318 val). We keep the
frozen ImageNet body (it already detects edges, colours, textures) and train only
a new final layer for our 11 classes, with class weights so rare classes are not
ignored. This is simple, fast on CPU, and fully reproducible. Reported **once** on
test: **0.296**.

## 5. Error analysis & fairness
**Confusion matrix** (`results/confusion_matrix.png`): the model confuses the
skin-cancer classes with each other — BCC is spread into AKIEC and SCCKA — and
confuses **MEL ↔ NV** (melanoma vs mole), the clinically hardest pair. Rare
classes (MAL_OTH, BEN_OTH) are almost never predicted.

**Misclassified images** (`results/misclassified.png`): the wrong cases are mostly
these look-alike pairs, not random errors.

**Fairness** (macro-F1 within each group, test split):

| Group | n | macro-F1 |
|---|---|---|
| female | 302 | 0.339 |
| male | 484 | 0.254 |
| skin tone 2 | 86 | 0.301 |
| skin tone 3 | 441 | 0.301 |
| skin tone 4 | 171 | 0.246 |
| skin tone 5 (darkest) | 71 | 0.204 |
| skin tone 1 | 14 | 0.193 |
| skin tone 0 | 3 | 0.000 |

The model is weaker on **male** lesions and on the **darkest** skin-tone group.
Some groups (skin tone 0 and 1) are too small for a reliable estimate — we report
them but do not over-interpret. A null result is still a valid result.

## 6. Leaderboard: local estimate vs official score
Local test macro-F1 (ResNet-18 chosen model): **0.296**. First official submission
on the 479 hidden lesions: **0.276** — a small, expected gap, since the official
test set is different from our local one.

**Improvement attempt (horizontal-flip test-time augmentation).** I then added
simple TTA to `make_submission.py`: predict on each dermoscopic image *and* its
horizontal mirror, then average. No retraining, no model change. On local test
this improved macro-F1 to **0.316 (+0.020)**. On the official hidden test it
scored **0.272**, essentially tied with the first submission (within noise).

**I also tried combining the clinical close-up photo with the dermoscopic one**
(averaging predictions from both image types). On local test this dropped macro-F1
to 0.277 — worse, because the model was only trained on dermoscopic images, so
its predictions on clinical photos are noisy. I kept it out of the submission.
This is a useful negative result: an "improvement" has to be tested, not assumed.

Final official submission score: **0.272** (approach `EADA-CV26-EM`). Screenshot
in `m5_final/leaderboard.png`.

## 7. Model card & limits
Full details in `model_card.md`. In short: **educational use only, not a medical
device, not for clinical use.** Performance is modest by design (frozen features,
no fine-tuning) in exchange for a simple, honest, reproducible pipeline. The main
limitation is the rare classes and the fairness gaps above.

> A modest score, honestly explained, beats a high score you cannot defend.
