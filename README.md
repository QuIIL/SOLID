# SOLID

This is the official PyTorch implementation of SOLID, which learns ordinal slide representations for computational
pathology. SOLID aligns slide embeddings from a multiple-instance learning (MIL) aggregator with **text-derived class
anchors** listed in rank order. The code follows the equations of the paper:

| Term | Paper | What it does |
|---|---|---|
| **SOA**: semantic ordinal alignment | Eq. 3 | `ℓ_align` is the image-to-anchor softmax cross-entropy at temperature τ. `ℓ_ord = (1/τ) Σ_{j≠y} d_ij · vᵀr_j` penalises similarity to the other anchors in proportion to the normalised rank distance `d_ij = \|y_j − y_i\| / (C − 1)`. |
| **OLC**: ordinal linearity consistency | Eqs. 4–6 | Cross-entropy over the scores `S^z = Σ_{h≠z} (v − r_h)ᵀ(r_z − r_h) / τ`. |
| **ROD**: ordinal anchor dispersion | Eq. 7 | Hinge `max(0, m − ‖r_i − r_j‖₂)` averaged over all anchor pairs, with the same margin m for every pair. |

`L_SOLID = L_SOA + L_OLC + L_ROD` (Eq. 8) and `L = λ_CE · L_CE + λ_SOLID · L_SOLID` (Eq. 2). With E epochs,
λ_CE = e / E in epoch e = 1, …, E, which rises linearly to 1 in the last epoch, and λ_SOLID = 1 − λ_CE (Section 3.3).

## Repository layout
```
solid/
  losses.py    SOA, OLC, ROD and SOLIDLoss
  model.py     gated ABMIL aggregator, projection into the shared 1024-d space, classifier
  anchors.py   class anchors: frozen RoBERTa text encoder + trainable projection
  prompts.py   class names and rank prompts of Table 1 ("A WSI showing a diagnosis of ... .")
  data.py      TRIDENT .h5 feature loading, fixed training bags packed into a float16 cache
  metrics.py   accuracy, macro F1-score, one-vs-rest macro AUROC, quadratic weighted kappa
train.py       training and evaluation entry point
splits/        splits of PANDA, BRACS, TCGA-NSCLC and DHMC-RCC -> TCGA-RCC, and the list of excluded slides
scripts/       commands for these four tasks with both patch encoders
tests/         checks of the losses, prompts, schedule and metrics against the paper
```

## Installation
```bash
git clone https://github.com/QuIIL/SOLID.git
cd SOLID
conda create -n solid python=3.10 -y
conda activate solid
pip install -r requirements.txt
```
The anchors use `roberta-base`, which is downloaded from Hugging Face on the first run. `--text_encoder conch` uses the
CONCH text encoder instead. It needs the CONCH package (see `requirements.txt`) and access to the gated weights at
[MahmoodLab/conch](https://huggingface.co/MahmoodLab/conch).

## Data preparation
SOLID trains on pre-extracted patch features. We extract them with [TRIDENT](https://github.com/mahmoodlab/TRIDENT)
at 20x magnification without overlap:

| Features | Patch encoder | Patch size | Feature dim |
|---|---|---|---|
| TITAN (CONCH v1.5 patch features) | `conch_v15` | 512 px (256 px for TCGA-NSCLC) | 768 |
| Prov-GigaPath | `gigapath` | 256 px | 1536 |

```bash
# inside a TRIDENT checkout
python run_batch_of_slides.py --task all --wsi_dir /data/BRACS/wsi --job_dir /data/BRACS \
    --patch_encoder gigapath --mag 20 --patch_size 256 --gpu 0
# -> /data/BRACS/20x_256px_0px_overlap/features_gigapath/<slide_id>.h5
```

### Cohorts
The split files list the slides that were analysed. `splits/excluded.csv` lists every slide of the source cohort that
is not in a split, with the reason. For PANDA, BRACS, TCGA-NSCLC and DHMC-RCC, the source list is the split file plus
the excluded list. For TCGA-RCC, the split (932) plus the excluded list (8) also contains `TCGA-5P-A9KF-01Z-00-DX1`,
which was analysed but is no longer listed in GDC Data Release 46.0 (932 + 8 − 1 = 939 slides, 890 + 8 − 1 = 897
patients).

| Cohort | Classes | Source | Released by the source | In the split file | Excluded |
|---|---|---|---|---|---|
| PANDA | 6 (benign, ISUP 1–5) | [Kaggle](https://www.kaggle.com/c/prostate-cancer-grade-assessment) `train.csv` | 10,616 biopsies | 10,608 | 8 |
| BRACS | 7 | [BRACS](https://www.bracs.icar.cnr.it/) | 547 WSIs, 189 patients | 538 WSIs, 188 patients | 9 |
| TCGA-NSCLC | 2 (LUAD, LUSC) | [GDC](https://portal.gdc.cancer.gov/), diagnostic slides | 1,053 WSIs, 956 patients | 987 WSIs, 893 patients | 66 |
| DHMC-RCC | 5 | [DHMC](https://bmirds.github.io/KidneyCancer/) | 563 WSIs | 562 | 1 |
| TCGA-RCC | 4 of the 5 | [GDC](https://portal.gdc.cancer.gov/), diagnostic slides of KICH, KIRC, KIRP | 939 WSIs, 897 patients | 932 WSIs, 890 patients | 8 |

GDC counts are those of Data Release 46.0. The classes are listed in `solid/prompts.py` in the order of Table 1. For
the RCC tasks this is normal kidney tissue, renal oncocytoma, chromophobe RCC, papillary RCC and clear cell RCC.
TCGA-RCC has no oncocytoma, and TCGA slides with sample type code 11 (solid tissue normal) are labelled *Normal*. LUAD
and LUSC have no natural order (LUAD = 0, LUSC = 1).

### Splits
`splits/<dataset>.csv` has one row per slide:

| column | meaning |
|---|---|
| `slide_id` | file name of the feature file without `.h5` |
| `patient_id` | patient identifier (the slide identifier for PANDA and DHMC, which release no patient identifiers) |
| `label` | class index in the order of `solid/prompts.py` |
| `source` | cohort the slide comes from (`main`, or `dhmc` / `tcga` for RCC) |
| `fold_k` | `train`, `val` or `test` for fold k |

* **PANDA**: 5-fold cross-validation with random slide-level folds. In each fold, 1/8 of the non-test slides form the
  validation set.
* **BRACS, TCGA-NSCLC**: 5-fold cross-validation with folds grouped by patient, so all slides of a patient are in the
  same subset. About 1/8 of the non-test patients form the validation set (7–13 % of the non-test slides for BRACS).
  The TCGA-NSCLC folds are balanced by label.
* **RCC**: trained on DHMC-RCC (481 training and 81 validation slides) and tested once on TCGA-RCC (932 slides).

In PANDA, BRACS and TCGA-NSCLC every slide is a test slide in exactly one fold. The validation set is held out from training and is not used for
model selection; its metrics are written next to the test metrics.

To use your own data, write a CSV in the same format and pass `--split`. Then add the class names and prompts to
`solid/prompts.py`.

## Training and evaluation
```bash
python train.py --dataset bracs \
    --feat_dir /data/BRACS/20x_256px_0px_overlap/features_gigapath

python train.py --dataset panda \
    --feat_dir /data/PANDA/20x_256px_0px_overlap/features_gigapath

# cohorts stored in different folders: map each split `source` to its directory
python train.py --dataset rcc \
    --feat_dir dhmc=/data/DHMC-RCC/20x_512px_0px_overlap/features_conch_v15 \
    --feat_dir tcga=/data/TCGA-RCC/20x_512px_0px_overlap/features_conch_v15
```
`scripts/run_all.sh` lists the commands for PANDA, BRACS, TCGA-NSCLC and DHMC-RCC → TCGA-RCC with both patch encoders.
A run stops if a slide of the split file has no feature file (`--allow_missing` skips such slides instead).

On the first run, the fixed 768-patch training bag of every slide is packed into `cache/` as a float16 memmap. Later
folds and runs reuse it, so training never re-reads the full `.h5` files. After the last epoch, each fold is evaluated
on the full bags of its validation and test slides. Results are written to `results/<dataset>/<name>/`:

* `config.json`: arguments of the run
* `fold<k>.json`: test and validation metrics, number of slides, training time
* `fold<k>.npz`: slide ids, patient ids, labels, predicted probabilities, slide embeddings and class anchors
* `fold<k>.pt`: model weights and textual projection head (with `--save_ckpt`)
* `summary.json`: test metrics as mean and sample standard deviation over the folds (RCC has a single test set and
  no standard deviation)

The metrics are those of Section 3.5: accuracy (Acc, in %), macro F1-score, AUROC computed one-vs-rest for each class
and macro-averaged, and quadratic weighted kappa (κ). On TCGA-RCC, where oncocytoma does not occur, AUROC and F1 are
averaged over the four classes present, and κ uses the rank distances of the five-class order. Finished folds are
skipped when a command is run again with the same arguments; a different configuration needs a new `--name`.

### Default hyper-parameters
| | value |
|---|---|
| Aggregator | gated ABMIL (attention dimension 512) with a linear + GELU + dropout (0.1) layer before and after pooling |
| Shared space | d = 1024. Both projection heads are linear layers. The slide embedding v is ℓ2-normalised and fed to the SOLID loss and to the classifier (ReLU + linear layer). |
| Anchors | rank prompts of Table 1, frozen RoBERTa-base text encoder, trainable textual projection head |
| SOA and OLC | τ = 0.07 |
| ROD | m = 1.0 |
| Loss weights | λ_CE = e / E for epoch e = 1 … E, λ_SOLID = 1 − λ_CE |
| Optimiser | AdamW, weight decay 0.05, batch size 24, 50 epochs, constant learning rate |
| Learning rate | 3e-5 for PANDA, 1e-3 for BRACS, TCGA-NSCLC and RCC |
| Mini-batches | every mini-batch holds two slides of every label, drawn at random, and is filled up to 24 with other training slides drawn uniformly at random; an epoch has ⌊N / 24⌋ such mini-batches, N training slides |

Further implementation settings: each slide is represented in training by a fixed random subset of 768 patch features
(the same subset in every epoch, drawn with seed 1234 and with replacement for slides with fewer patches); all patches
are used for evaluation. A prompt is padded to 77 tokens, and its embedding is the first-token state plus the mean of
the final RoBERTa hidden states over the 77 positions. Training uses bf16 autocast and TF32 matrix products, with seed
1234 for initialisation and seed 1234 + fold for mini-batch sampling.

τ, m, the weights of the three SOLID terms, learning rate, weight decay, batch size, epochs, patches per bag, seed, prompts
(`--prompt simple` uses the class names of Table 1) and text encoder can be changed from the command line
(`python train.py -h`).

## Using the SOLID loss in your own pipeline
```python
import torch.nn.functional as F
from solid.losses import SOLIDLoss
from solid.anchors import TextAnchors

# one prompt per class, in rank order
anchors = TextAnchors(["A WSI showing a diagnosis of benign prostate tissue.", ...]).to(device)
solid = SOLIDLoss(tau=0.07, margin=1.0)
# optimise the parameters of your slide model and anchors.proj.parameters() (the text encoder stays frozen)

lam_ce = (epoch + 1) / epochs                 # epoch counts from 0; rises linearly to 1, the SOLID weight is 1 - lam_ce
v, logits = model(bags)                       # L2-normalised slide embedding (1024-d) and classifier logits
r = anchors(device)                           # [C, 1024], L2-normalised
rep, parts = solid(v, r, y)                   # every mini-batch should hold >= 2 slides of every label
loss = lam_ce * F.cross_entropy(logits, y) + (1 - lam_ce) * rep
```
`L_SOA` can be negative: `ℓ_ord` is a weighted sum of cosine similarities and is not bounded below by zero.

## Tests
```bash
python -m pytest tests
```
