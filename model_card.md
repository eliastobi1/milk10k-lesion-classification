# Model Card — MILK10k ResNet-18 Lesion Classifier

## Model
ResNet-18 pretrained on ImageNet, body frozen, final layer replaced by a new
11-way linear classifier trained on MILK10k dermoscopic images. Input: one
dermoscopic image resized to 224×224, ImageNet-normalised. Output: 11 class
probabilities (AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC).

## Intended use
Educational project only. A tool to study honest evaluation of an image
classifier on a real, imbalanced dermatology dataset.

## Out of scope / must NOT be used for
- **Not for any clinical, diagnostic, or screening use.** It is not a medical
  device and has not been clinically validated.
- Not for images unlike MILK10k dermoscopy (other cameras, lighting, body sites).

## Training data
MILK10k training set: 5,240 lesions (one dermoscopic image each), single verified
label across 11 classes. Lesion-level 70/15/15 split with a fixed seed; no lesion
appears in more than one split. Classes are highly imbalanced (BCC 2,522 vs
MAL_OTH 9).

## Metrics (test split, macro-F1 = every class counts equally)
- ResNet-18 (chosen): **val 0.318 / test 0.296**
- Random forest baseline: val 0.228 / test 0.225
- CNN from scratch: val 0.202 / test 0.190

## Known limitations / fairness
- Rare classes (MAL_OTH, BEN_OTH, DF, INF, VASC) have very few examples; their
  per-class F1 is low and unstable.
- Macro-F1 differs by **sex** (female 0.339 vs male 0.254) and by **skin-tone
  class** (mid-tones ~0.30 vs darkest group 0.204). Some groups are small, so
  these gaps are indicative, not conclusive.
- Frozen features only (no fine-tuning), so performance is modest by design, in
  exchange for a fast, simple, reproducible pipeline.

## How to reproduce
See README. Fixed seed (42); `python m5_final/make_submission.py` regenerates the
exact leaderboard file.
