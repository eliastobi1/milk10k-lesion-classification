# MILK10k Lesion Classification: Final Report

Author: Elias Messifat. Approach name on the leaderboard: EADA-CV26-EM.

## 1. Problem and data
MILK10k is a real dermatology dataset. Each case is a skin lesion that doctors suspected could be dangerous, and the task is to look at one dermoscopic image and pick one of 11 diagnoses. I trained on 5,240 lesions, each with one dermoscopic image and one confirmed label.

The classes are very uneven. BCC has 2,522 lesions while MAL_OTH has only 9 (BEN_OTH has 44, VASC 47, INF 50 and DF 52). This matters because the leaderboard uses macro-F1, which gives every class the same weight. A rare class counts as much as a common one, so ignoring them hurts the score a lot.

## 2. How I split the data
Every lesion has two photos, a dermoscopic one and a clinical one. If one photo of a lesion ended up in training and the other in testing, the model could just recognise that lesion instead of learning the disease. To avoid this I split by lesion, so both photos of a lesion always stay together. I also only use the dermoscopic photo, which is what the leaderboard scores.

The split is 70% train, 15% validation and 15% test, keeping the class proportions the same in each part (seed 42). That gives 3,668 lesions for training, 786 for validation and 786 for testing. The code checks that no lesion appears in two parts. I only made choices using the validation set, and I looked at the test score once at the end.

## 3. The three models
All three models use the same split and the same metric, so the comparison is fair.

| Model | What it is | Val F1 | Test F1 |
|---|---|---|---|
| Random forest | 12 simple colour and texture numbers per image, fed to a random forest | 0.228 | 0.225 |
| CNN from scratch | A small 4 block neural network trained only on this data | 0.202 | 0.190 |
| ResNet-18 transfer | A network already trained on ImageNet, with a new final layer for our 11 classes | 0.318 | 0.296 |

Transfer learning won clearly. The CNN trained from scratch did not even beat the random forest. With only a few thousand images and very uneven classes, a network has a hard time learning good features on its own. Borrowing features that ImageNet already learned works much better.

## 4. The model I chose
I picked the model with the best validation score, which was ResNet-18 transfer (0.318). I kept the ImageNet part frozen, since it already knows how to see edges, colours and textures, and trained only the new final layer. I gave rare classes a higher weight in the loss so the model does not ignore them. This is simple, runs on a normal CPU and gives the same result every time. Its test score, measured once, is 0.296.

## 5. Where it goes wrong, and fairness
The confusion matrix (Figure 1) shows that the model mixes up the different skin cancer types. BCC gets spread into AKIEC and SCCKA. It also confuses melanoma with a normal mole (MEL and NV), which is the hardest pair in practice. The rare classes MAL_OTH and BEN_OTH are almost never predicted.

Misclassified images (Figure 2) show that most mistakes are between look-alike lesions, not random errors.

I also checked the macro-F1 inside different groups of patients on the test split.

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

The model does worse on male patients and on the darkest skin tone group. Skin tones 0 and 1 have too few patients to say anything reliable, so I show them but do not draw conclusions from them.

## 6. Leaderboard score versus my own estimate
My local test score for the chosen model was 0.296. My first official submission on the 479 hidden lesions scored 0.276. A small gap like this is normal, because the official test set is a different set of patients.

I then tried one cheap improvement, which was flip averaging. For each image the model predicts on the normal image and on its mirror image, and I average the two. There is no retraining. On my local test it raised the score from 0.296 to 0.316, but on the official test it scored 0.272, which is basically the same as before. So the gain did not carry over, and the difference is within normal noise.

I also tried adding the clinical close-up photo and averaging its prediction with the dermoscopic one. On my local test this lowered the score to 0.277. The model was only trained on dermoscopic images, so it is not good at reading clinical photos. I left this out of the final submission. It was a useful reminder that an idea has to be tested before you trust it.

My final official score is 0.272 (approach name EADA-CV26-EM). The screenshot is in m5_final/leaderboard.png.

## 7. Limits
The full details are in model_card.md. This model is for learning only. It is not a medical device and must not be used for real diagnosis. The score is modest on purpose, since I kept the pretrained part frozen and did not fine tune it, in exchange for a pipeline that is simple and easy to reproduce. The main weaknesses are the rare classes and the gaps between patient groups described above.
