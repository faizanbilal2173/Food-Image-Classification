# Food Image Classification with Calorie Estimation: Project Guide

**Course:** Artificial Neural Networks & Deep Learning
**Domain:** Computer vision · **Network type:** Convolutional Neural Network (CNN)

This guide explains the whole project: what it does, how the pieces fit together, what every
file and function is for, which libraries are used and why, and how the trained model is
converted to run offline on a phone. It is written as source material for the presentation.

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [System architecture](#2-system-architecture)
3. [File structure](#3-file-structure)
4. [Datasets](#4-datasets)
5. [Data pipeline: `src/data.py`](#5-data-pipeline-srcdatapy)
6. [CNN models: `src/models.py`](#6-cnn-models-srcmodelspy)
7. [Training: `train.py` and `src/engine.py`](#7-training-trainpy-and-srcenginepy)
8. [Evaluation: `evaluate.py` and `compare.py`](#8-evaluation-evaluatepy-and-comparepy)
9. [Calorie estimation: `src/calories.py`](#9-calorie-estimation-srccaloriespy)
10. [Inference: `predict.py`](#10-inference-predictpy)
11. [Website: `server.py` and `web/`](#11-website-serverpy-and-web)
12. [Model conversion for mobile: `export_mobile.py`](#12-model-conversion-for-mobile-export_mobilepy)
13. [Flutter mobile app: `mobile/`](#13-flutter-mobile-app-mobile)
14. [Helper scripts](#14-helper-scripts)
15. [Libraries and their purpose](#15-libraries-and-their-purpose)
16. [Results](#16-results)
17. [Limitations and future work](#17-limitations-and-future-work)
18. [How to run everything](#18-how-to-run-everything)
19. [Glossary of deep-learning terms](#19-glossary-of-deep-learning-terms)
20. [Suggested presentation outline](#20-suggested-presentation-outline)

---

## 1. What the project does

A user photographs a meal. A **CNN** classifies the photo as one of **127 dishes** (101
international dishes from Food-101 plus 26 Pakistani/Indian dishes). A **calorie table** then
converts the predicted dish into an estimated calorie count for a typical serving, scaled by a
portion size the user chooses.

```
photo ─► CNN (EfficientNet-B0) ─► probabilities for 127 dishes ─► calorie table ─► "Biryani · 595 kcal"
```

The project has four deliverables:

| Deliverable | What it is |
|---|---|
| **Training pipeline** (Python, PyTorch) | Loads datasets, trains CNNs, evaluates them, compares a CNN built from scratch with transfer learning |
| **Website** (FastAPI + HTML/JS) | Upload, paste or capture a photo in the browser and get the calorie estimate |
| **Mobile app** (Flutter) | iOS/Android app that runs the CNN **offline on the phone**, with a daily calorie log |
| **Experiments and report material** | Accuracy, confusion matrices, training curves, calorie error, model-compression results |

### Why two steps (classify, then look up calories)?

Calories can't be read directly from pixels: two plates that look alike can differ a lot in
oil, sugar or portion. So the problem is split:
1. **Recognition** (a deep-learning problem): what dish is this?
2. **Nutrition lookup** (a knowledge problem): how many calories does a typical serving of that dish have?

This also makes the calorie estimate explainable. The app shows *which* dish it assumed, and the
user can correct it.

---

## 2. System architecture

```mermaid
flowchart LR
    subgraph Data["Datasets"]
        F101["Food-101<br/>(Hugging Face)"]
        DESI["Indian food datasets<br/>(Hugging Face)"]
        CUST["data/custom/<br/>Pakistani dishes"]
    end

    subgraph Train["Training (Python / PyTorch)"]
        DATA["src/data.py<br/>merge, split, augment"]
        MODEL["src/models.py<br/>FoodCNN / EfficientNet"]
        TRAIN["train.py<br/>+ src/engine.py"]
        EVAL["evaluate.py"]
    end

    CKPT[("runs/&lt;name&gt;/best.pt<br/>trained weights")]

    subgraph Serve["Using the model"]
        PRED["predict.py<br/>FoodPredictor"]
        SERVER["server.py<br/>FastAPI REST API"]
        WEB["web/<br/>browser UI"]
        EXPORT["export_mobile.py<br/>PyTorch → ONNX"]
        APP["mobile/ Flutter app<br/>ONNX Runtime, offline"]
    end

    CAL["data/calories.csv"]

    F101 --> DATA
    DESI --> DATA
    CUST --> DATA
    DATA --> TRAIN
    MODEL --> TRAIN
    TRAIN --> CKPT
    CKPT --> EVAL
    CKPT --> PRED --> SERVER --> WEB
    CKPT --> EXPORT --> APP
    CAL --> PRED
    CAL --> EXPORT
```

**Two ways the trained model is used:**

| | Website | Mobile app |
|---|---|---|
| Where the CNN runs | On the computer running `server.py` (PyTorch) | On the phone (ONNX Runtime) |
| Needs internet / server | Yes | No (fully offline) |
| Model format | PyTorch checkpoint `best.pt` | ONNX file `model.onnx` |
| Communication | HTTP REST API (`POST /api/predict`) | None (local function call) |

---

## 3. File structure

```
Food Image Classification/
│
├── README.md                  Quick start, results, commands
├── requirements.txt           Python dependencies
├── run_experiments.sh         Runs every training experiment in sequence
│
├── data/
│   ├── calories.csv           kcal/100 g, serving size and serving description for all 127 dishes
│   ├── custom/                Our own Pakistani-dish images, one folder per dish
│   │   ├── nihari/  haleem/  karahi/  chicken_tikka/  butter_chicken/  paratha/
│   │   ├── biryani/ chapati/ samosa/ chai/          (extra images merged into existing classes)
│   │   └── ATTRIBUTION.csv    Source, creator and licence of every image
│   └── custom_raw/            Unreviewed downloads (not used for training; git-ignored)
│
├── src/                       Reusable Python package (the "library" part)
│   ├── data.py                Dataset loading, merging, splitting, augmentation, DataLoader
│   ├── models.py              FoodCNN (from scratch) + transfer-learning backbones
│   ├── engine.py              One training epoch / one evaluation pass
│   ├── calories.py            Calorie table and calorie estimation
│   └── utils.py               Device selection, seeding, top-k accuracy, plots
│
├── train.py                   Command-line training script
├── evaluate.py                Test-set metrics, confusion matrix, calorie error
├── compare.py                 Results table + curves comparing several runs
├── predict.py                 Classify photos from the command line (FoodPredictor class)
├── export_mobile.py           Convert PyTorch → ONNX for the phone; compare float32 / int8
├── server.py                  FastAPI web server: REST API + serves the website
├── app.py                     Alternative quick demo UI built with Gradio
│
├── web/                       Website frontend (no framework, plain HTML/CSS/JS)
│   ├── index.html             Page layout: upload/camera tabs, portion slider, results
│   ├── style.css              Styling
│   └── app.js                 Camera capture, upload, calls /api/predict, renders results
│
├── scripts/
│   └── fetch_openverse.py     Downloads Creative-Commons dish photos with attribution
│
├── runs/                      Training outputs (git-ignored)
│   ├── effnet_20/  scratch_20/  effnet_desi/  effnet_all/  effnet_pk/
│   │   ├── best.pt                    best checkpoint (weights + class names + settings)
│   │   ├── history.json               loss/accuracy per epoch
│   │   ├── training_curves.png        loss & accuracy plots
│   │   ├── summary.json               test accuracy, parameter count
│   │   ├── test_metrics.json          full test metrics incl. calorie error
│   │   ├── classification_report.csv  precision/recall/F1 per dish
│   │   └── confusion_matrix.png
│   ├── comparison_20/         results.md + curves.png (EfficientNet vs scratch)
│   ├── mobile_export/         model_fp32.onnx, model_int8.onnx
│   └── logs/                  training logs
│
├── release/                   Ready-to-install Android APKs (one per CPU type)
├── mobile/                    Flutter app (iOS + Android)
│   ├── pubspec.yaml           Dart dependencies + bundled assets
│   ├── assets/
│   │   ├── model.onnx         The CNN, exported by export_mobile.py (16.7 MB)
│   │   └── foods.json         Class names + calorie table + preprocessing constants
│   ├── lib/
│   │   ├── main.dart          App entry point and theme
│   │   ├── classifier.dart    On-device inference (preprocessing + ONNX Runtime + calories)
│   │   ├── home_page.dart     Main screen: camera/gallery, portion, results, today's total
│   │   ├── settings_page.dart On-device/server switch, server URL, daily goal
│   │   ├── log_page.dart      Today's meals (swipe to delete)
│   │   ├── api.dart           Data types + optional HTTP client for server.py
│   │   └── store.dart         Saves settings and meal log on the device
│   ├── ios/                   iOS project (Podfile, Info.plist permissions, LocalPods/)
│   ├── android/               Android project (manifest permissions, Gradle)
│   └── test/widget_test.dart  Unit test for JSON parsing
│
└── docs/
    └── PROJECT_GUIDE.md       This document
```

**Why this layout?** `src/` holds reusable building blocks; the top-level scripts are thin
command-line programs that combine them. The same `FoodCNN`, data pipeline and calorie code are
used by training, evaluation, the website and the export, so there is only one implementation
of each idea.

---

## 4. Datasets

### 4.1 Sources

| Source key | Dataset | Classes | Images | Licence / origin |
|---|---|---|---|---|
| `food101` | **Food-101** (Bossard et al., ECCV 2014), Hugging Face `ethz/food101` | 101 | 101,000 (750 train + 250 test per class) | Research dataset |
| `desi` | `rajistics/indian_food_images` (Hugging Face) | 20 | 6,269 | Hugging Face dataset |
| `desi` | `bharat-raghunathan/indian-foods-dataset` (Hugging Face) | 15 | 4,770 | Hugging Face dataset |
| `custom` | Kaggle *Pakistani Dishes Dataset* (original photos only) | 8 used | 800 | ODbL database, contents © original authors |
| `custom` | Openverse (Wikimedia Commons / Flickr), hand-reviewed | 3 | 34 | Creative Commons, see ATTRIBUTION.csv |

Datasets are downloaded automatically by the Hugging Face `datasets` library on first use and
cached in `~/.cache/huggingface`.

### 4.2 Merging labels from different datasets

Different datasets name the same dish differently (`butter_naan`, `naan`; `paani_puri`,
`panipuri`). The `rename` maps in `src/data.py` unify them, and dishes that also exist in
Food-101 are mapped onto the Food-101 class, so the label space has no duplicates:

| Original label | Unified label |
|---|---|
| `burger` | `hamburger` (Food-101) |
| `butter_naan` | `naan` |
| `dal_makhani` | `dal` |
| `kaathi_rolls`, `kathiroll` | `kathi_roll` |
| `kadai_paneer`, `paneer` | `paneer_curry` |
| `masala_dosa` | `dosa` |
| `paani_puri`, `panipuri` | `pani_puri` |
| `pakode` | `pakora` |
| `cholebhature` | `chole_bhature` |
| `pavbhaji` / `vadapav` | `pav_bhaji` / `vada_pav` |

### 4.3 Building the Pakistani-dish data

No public dataset contained **nihari** or **karahi**, and haleem was only in one Kaggle set.

1. **Kaggle Pakistani Dishes Dataset:** used only its 100 *original* photos per class. Its
   second folder holds augmented copies of the same photos (stretched edges, mirrored text);
   using them could put copies of one photo in both train and test and inflate accuracy.
2. **Openverse API** (`scripts/fetch_openverse.py`): downloaded Creative-Commons photos for
   nihari, karahi and haleem, logging title, creator, licence and source for each.
3. **Manual review:** every downloaded image was checked on a contact sheet. People, restaurant
   signs, sketches, street scenes and wrong dishes were removed: 13 nihari, 11 karahi and 10
   haleem photos were kept.

### 4.4 Train / validation / test split

| Split | Taken from | Used for |
|---|---|---|
| **train** | 90 % of each source's training split (stratified per class) | Learning the weights |
| **val** | 10 % of the training split | Choosing the best epoch, early stopping |
| **test** | Each source's official test split (20 % held out for `custom`) | Final, untouched evaluation |

"Stratified" means the split is done per class, so every dish keeps the same proportion in each split.

---

## 5. Data pipeline: `src/data.py`

**Purpose:** turn several image datasets into one PyTorch dataset with unified labels, correct
splits and data augmentation.

| Name | Type | What it does |
|---|---|---|
| `Part` | dataclass | Describes one dataset: Hugging Face id, train/test split names, `rename` map, or a local folder (`data_dir`) |
| `SOURCES` | dict | Maps `food101`, `desi`, `custom` to their `Part`s |
| `build_transforms(img_size)` | function | Returns the **training transform** (augmentation) and the **evaluation transform** |
| `MultiSourceDataset` | class (`torch.utils.data.Dataset`) | Holds rows from several datasets as `(split_id, row, label)`; `__getitem__` loads one image, converts it to RGB, applies the transform and returns `(tensor, label)` |
| `DataBundle` | dataclass | Return value of `load_food`: `train`, `val`, `test` datasets + `class_names` |
| `_load_part(part)` | function | Downloads/loads one dataset via Hugging Face `datasets` (or `imagefolder` for `data/custom`) |
| `load_food(...)` | function | **Main entry point.** Loads the chosen sources, unifies labels, optionally picks a random subset of classes (`num_classes`), caps images per class, makes stratified train/val/test splits and returns a `DataBundle` |
| `make_loader(...)` | function | Wraps a dataset in a `DataLoader` (batching, shuffling, parallel loading). With `balance=True` it uses a `WeightedRandomSampler` so rare classes are drawn more often |

### Image transforms

**Training (augmentation):** creates a different variation of each image every epoch, so the
network learns the dish rather than memorising specific photos.

| Step | Effect |
|---|---|
| `RandomResizedCrop(224, scale=(0.6, 1.0))` | Random zoom/crop, as if the photo were taken closer or further away |
| `RandomHorizontalFlip()` | Mirror image |
| `RandomRotation(15)` | Tilt up to ±15° |
| `ColorJitter(0.25, 0.25, 0.25, 0.03)` | Random brightness, contrast, saturation, hue (different lighting) |
| `ToTensor()` | Image → tensor with values 0–1, shape 3×224×224 |
| `Normalize(ImageNet mean/std)` | Same input statistics the pretrained network saw |
| `RandomErasing(p=0.2)` | Blanks a random rectangle (robust to occlusion) |

**Evaluation (deterministic):** `Resize(255)` (shorter side) → `CenterCrop(224)` → `ToTensor` → `Normalize`.

### Balanced sampling

Nihari has 9 training images while Food-101 classes have 225. Without correction, the network
would rarely see nihari. With `--balance`, each image is drawn with weight `1/√(class count)`,
a compromise between the natural distribution and full balancing (full balancing would show the
same 9 nihari photos far too often and overfit).

---

## 6. CNN models: `src/models.py`

**Purpose:** define the networks. Two families are compared: a CNN built **from scratch** and
**transfer learning** from ImageNet-pretrained networks.

| Name | What it does |
|---|---|
| `conv_block(in_ch, out_ch, drop)` | Builds one block: `Conv3×3 → BatchNorm → ReLU → Conv3×3 → BatchNorm → ReLU → MaxPool2×2 → Dropout2d` |
| `FoodCNN` | The from-scratch CNN: 5 conv blocks + global average pooling + 2-layer classifier |
| `FoodCNN._init_weights` | Kaiming (He) initialisation for conv layers, a good start for ReLU networks |
| `ARCHS` | The available architectures: `scratch`, `resnet50`, `efficientnet_b0`, `mobilenet_v3` |
| `build_model(arch, num_classes)` | Creates the network; for pretrained backbones it loads ImageNet weights and **replaces the last layer** with a new one for our number of dishes |
| `head_parameters(model, arch)` | Returns the parameters of the new classification head |
| `set_backbone_trainable(model, arch, trainable)` | Freezes/unfreezes everything except the head |
| `count_parameters(model)` | Total and trainable parameter counts |
| `load_checkpoint(path)` | Rebuilds the right architecture from a `best.pt` file and loads its weights |

The top of the file also points Python's SSL at the `certifi` certificate bundle. The python.org
macOS Python has no root certificates, which otherwise breaks downloading pretrained weights.

### 6.1 FoodCNN (from scratch)

| Layer | Output shape (for 224×224 input) |
|---|---|
| Input image | 3 × 224 × 224 |
| Block 1 (32 filters) | 32 × 112 × 112 |
| Block 2 (64 filters) | 64 × 56 × 56 |
| Block 3 (128 filters) | 128 × 28 × 28 |
| Block 4 (256 filters) | 256 × 14 × 14 |
| Block 5 (512 filters) | 512 × 7 × 7 |
| Global average pooling | 512 |
| Dropout(0.4) → Linear(512→256) → ReLU → Dropout(0.2) | 256 |
| Linear(256→classes) | number of dishes (logits) |

About **4.9 M parameters**. Each block halves the spatial size and doubles the filters: early
layers detect edges and colours, later layers detect textures and shapes (rice grains, fried
surfaces, gravy).

### 6.2 Transfer learning (EfficientNet-B0 and others)

**EfficientNet-B0** (about 4.0 M parameters) was trained by its authors on **ImageNet** (1.2 M
images, 1,000 classes). Its convolutional layers already know general visual features. We:
1. keep those layers (the **backbone**),
2. replace the final classifier with `Dropout(0.3) → Linear(1280 → number of dishes)`,
3. **phase 1** (`--freeze-epochs 1`): train only the new head while the backbone is frozen,
4. **phase 2**: unfreeze everything and fine-tune, with the backbone learning rate 10× lower
   than the head's (`--backbone-lr-mult 0.1`), so pretrained features are adjusted gently
   rather than destroyed.

EfficientNet-B0 was chosen as the main model because it is accurate, small, fast, and
designed for mobile phones, which matters for the offline app.

---

## 7. Training: `train.py` and `src/engine.py`

### `train.py`

| Function | What it does |
|---|---|
| `parse_args()` | Command-line options (architecture, epochs, learning rate, sources, class subset, balancing, …) |
| `main()` | The full training procedure below |

**Training procedure (`main`):**
1. Seed random generators (`seed_everything`), pick the device (Apple GPU via MPS, CUDA or CPU).
2. `load_food(...)` builds the datasets; `make_loader(...)` builds the loaders.
3. `build_model(...)` creates the network.
4. **Optimizer: AdamW** with two parameter groups for transfer learning (backbone = 0.1 × LR, head = LR) and weight decay 1e-4.
5. **Learning-rate schedule: OneCycleLR.** LR warms up for the first 15 % of steps, then decays smoothly (cosine), which gives fast, stable convergence.
6. **Loss: cross-entropy with label smoothing 0.1.** Target is 0.9 for the true class instead of 1.0, which discourages over-confidence.
7. For each epoch: freeze/unfreeze the backbone, `train_one_epoch`, then `evaluate` on validation.
8. **Checkpointing:** whenever validation accuracy improves, save `best.pt`.
9. **Early stopping:** stop if validation accuracy hasn't improved for `--patience` epochs.
10. Save `history.json` and `training_curves.png`, reload the best checkpoint, evaluate on the **test** set, save `summary.json`.

**What `best.pt` contains:** model weights, architecture name, class names (in output order),
image size, best epoch and validation accuracy, and all training arguments. That is enough for
any other script to rebuild the exact model and data split.

### `src/engine.py`

| Function | What it does |
|---|---|
| `train_one_epoch(...)` | For each batch: forward pass → loss → `backward()` (backpropagation) → **gradient clipping** (max norm 5) → optimizer step → scheduler step. Returns average loss and accuracy |
| `evaluate(...)` | No-gradient pass over a dataset; returns loss, top-1 and top-5 accuracy, and optionally all softmax probabilities and true labels |

### `src/utils.py`

| Function | What it does |
|---|---|
| `get_device()` | Chooses CUDA → Apple MPS → CPU |
| `seed_everything(seed)` | Makes runs reproducible |
| `save_json(obj, path)` | Writes results files |
| `topk_correct(logits, targets, ks)` | Counts how often the true dish is in the top-1 / top-5 predictions |
| `plot_history(history, path)` | Draws the loss and accuracy curves |

---

## 8. Evaluation: `evaluate.py` and `compare.py`

### `evaluate.py`

| Function | What it does |
|---|---|
| `plot_confusion(cm, class_names, path)` | Draws a normalised confusion matrix (rows = true dish, columns = predicted dish) |
| `main()` | Rebuilds the exact test split from the checkpoint's saved arguments, runs the model, computes all metrics, writes the report files |

**Metrics computed:**

| Metric | Meaning |
|---|---|
| **Top-1 accuracy** | % of photos where the most likely prediction is correct |
| **Top-5 accuracy** | % where the correct dish is among the 5 most likely |
| **Precision** (per class) | Of the photos predicted as X, how many really are X |
| **Recall** (per class) | Of the real X photos, how many were found |
| **Macro-F1** | Harmonic mean of precision and recall, averaged equally over all dishes (so rare dishes count as much as common ones) |
| **Most-confused pairs** | Which dishes get mixed up (e.g. steak vs filet mignon) |
| **Calorie MAE** | Mean absolute error in kcal per serving between the estimate and the calorie value of the *true* dish |
| **Calorie MAPE** | Same error as a percentage |

### `compare.py`

| Function | What it does |
|---|---|
| `load(run)` | Reads a run's summary, history and test metrics |
| `main()` | Writes a Markdown results table and a plot comparing validation curves of several runs (used for EfficientNet vs scratch) |

---

## 9. Calorie estimation: `src/calories.py`

**Data:** `data/calories.csv` has one row per dish: `food, kcal_per_100g, serving_g, serving_desc`,
for example `biryani,170,350,1 plate`.

| Name | What it does |
|---|---|
| `FoodInfo` | One dish's nutrition row; property `kcal_per_serving` |
| `CalorieTable` | Loads the CSV; `table["biryani"]` returns its `FoodInfo` |
| `CalorieTable.serving_vector(class_names)` | kcal per serving for every class, in model output order |
| `CalorieTable.estimate(probs, class_names, portion)` | Turns a probability vector into a calorie estimate |
| `pretty(name)` | `"chicken_tikka"` → `"Chicken Tikka"` |

**Formulas:**

- kcal per serving = kcal per 100 g × serving grams / 100
  (biryani: 170 × 350 / 100 = **595 kcal**)
- **Top-1 estimate** = kcal per serving of the most likely dish × portion
- **Probability-weighted estimate** = Σ over all dishes of p(dish | photo) × kcal(dish) × portion.
  This hedges when the model is unsure between dishes with very different calories.

**Note:** calorie values are approximate typical averages written for this project, not
laboratory measurements. For cited figures, check them against USDA FoodData Central or a
Pakistani food-composition table.

---

## 10. Inference: `predict.py`

| Name | What it does |
|---|---|
| `FoodPredictor.__init__(ckpt_path)` | Loads the checkpoint, evaluation transform and calorie table |
| `FoodPredictor.probabilities(image)` | Preprocesses the image and runs the CNN with **test-time augmentation (TTA)**: the photo and its mirror image are both classified and their logits averaged before softmax. That usually gives a small, free accuracy gain |
| `FoodPredictor.predict(image, portion, k)` | Returns the dish, confidence, serving info, both calorie estimates and the top-k candidates |
| `main()` | Command line: `python predict.py --ckpt … photo.jpg --portion 1.5` |

`FoodPredictor` is reused by the website server and the Gradio demo.

---

## 11. Website: `server.py` and `web/`

### Backend: `server.py` (FastAPI)

The browser sends the photo to a REST API; the server runs PyTorch and returns JSON.

| Name | What it does |
|---|---|
| `app = FastAPI(...)` | The web application |
| `list_models()` | Finds finished models in `runs/*/best.pt` (skips debug runs and runs still training) |
| `default_model()` | Picks the model that knows the most dishes, then the most accurate |
| `get_predictor(name)` | Loads a model once and caches up to 4 (`lru_cache`), so later requests are fast |
| `GET /api/models` | Lists available models with accuracy |
| `POST /api/predict` | Receives `image` (file), `portion`, `model`; validates size (≤ 15 MB) and portion (0.1–5); fixes phone photo rotation (`ImageOps.exif_transpose`); returns dish, confidence, kcal, serving, top-5 |
| `GET /` and `/static` | Serves the website files from `web/` |

Example response of `POST /api/predict`:
```json
{
  "label": "Biryani", "confidence": 0.83, "kcal": 595, "kcal_expected": 573,
  "serving_desc": "1 plate", "serving_g": 350, "kcal_per_100g": 170,
  "topk": [{"label": "Biryani", "prob": 0.83, "kcal": 595},
           {"label": "Fried Rice", "prob": 0.13, "kcal": 495}],
  "model": "effnet_pk", "num_classes": 127
}
```

**Why HTTP and not HTTPS?** The server runs on the local machine or Wi-Fi, where there is no
domain for a TLS certificate. For public deployment it would run behind HTTPS.

### Frontend: `web/`

| File | What it does |
|---|---|
| `index.html` | Layout: "Upload photo" / "Use camera" tabs, drop zone, phone-camera button, portion slider, model selector, result card |
| `style.css` | Responsive styling (works on phones) |
| `app.js` | Tab switching; file upload, drag-and-drop and paste; **live camera** with `navigator.mediaDevices.getUserMedia` (capture a video frame onto a `<canvas>`, convert to JPEG); sends `FormData` to `/api/predict` with `fetch`; renders dish, kcal, confidence bar, low-confidence warning and top-5 |

### `app.py` (Gradio, optional)

A quick alternative UI built with Gradio in about 60 lines (`build_ui`, `latest_checkpoint`).
Useful for a fast demo without the custom website.

---

## 12. Model conversion for mobile: `export_mobile.py`

### 12.1 Why convert at all?

A PyTorch checkpoint needs Python and PyTorch to run, and phones have neither. The model has to
be converted to a format that a small, phone-friendly runtime can execute.

### 12.2 What we use: ONNX + ONNX Runtime

| Technology | What it is | Its role here |
|---|---|---|
| **ONNX** (Open Neural Network Exchange) | An open, framework-independent file format that describes a neural network as a graph of standard operations (Conv, Add, Sigmoid, …) plus its weights | The single file `model.onnx` that holds our trained CNN |
| **`torch.onnx.export`** (part of PyTorch) | Traces the model with a sample input and writes the ONNX graph | Converts `best.pt` → `model.onnx` |
| **`onnx`** (Python library) | Loads, validates and saves ONNX files | `onnx.checker.check_model` validates the export |
| **ONNX Runtime** (`onnxruntime`, by Microsoft) | A fast inference engine for ONNX models on servers, desktops, Android and iOS | In Python: checks the exported model gives the same answers as PyTorch, benchmarks it, quantizes it. On the phone: runs the model |
| **`onnxruntime.quantization`** | Tools to convert weights/activations to 8-bit integers | Our int8 experiment |
| **`flutter_onnxruntime`** (Dart package) | Connects Flutter to ONNX Runtime's native iOS/Android libraries | Runs `model.onnx` inside the app |

**Why ONNX instead of TensorFlow Lite or Core ML?**
- PyTorch exports ONNX **natively and reliably**. TFLite needs extra converters that often break
  on newer PyTorch versions.
- **One file works on both iOS and Android.** Core ML is iOS-only.
- It's easy to verify: the same ONNX file can be tested in Python before it goes to the phone.

### 12.3 What `export_mobile.py` does, step by step

| Function | What it does |
|---|---|
| `export_onnx(model, img_size, path)` | Calls `torch.onnx.export` with a dummy 1×3×224×224 input, **opset 18**, input name `input`, output name `logits`, and a **dynamic batch dimension** (so the app can send 2 images at once for test-time augmentation). Then folds everything into one file and validates it |
| `quantize_int8(fp32, out, calib)` | **Static post-training quantization** with ONNX Runtime: pre-processes the graph, runs 300 real validation images through it to measure activation ranges (*calibration*), and stores weights and activations as 8-bit integers in QDQ format, per-channel |
| `batches(ds, n)` | Picks `n` random images from a dataset as a numpy batch |
| `main()` | 1) export float32 ONNX, 2) quantize to int8, 3) run PyTorch, ONNX float32 and ONNX int8 on 1,500 test images, 4) print size, accuracy, agreement with PyTorch and CPU latency, 5) copy the chosen model to `mobile/assets/model.onnx` and write `mobile/assets/foods.json` |

`foods.json` contains everything the phone needs besides the weights: class names in output
order, display labels, calorie data per dish, and preprocessing constants (image size 224,
resize 255, ImageNet mean/std). Keeping these next to the model means the app can't fall out of
sync with it.

### 12.4 Conversion results (127-dish model, 1,500 test images)

| Format | Size | Top-1 | Same prediction as PyTorch | CPU time / image |
|---|---|---|---|---|
| PyTorch float32 | 16.7 MB | 79.3 % | — | — |
| **ONNX float32 (shipped in app)** | 16.7 MB | **79.3 %** | **100 %** | 8.7 ms |
| ONNX float16 | 8.4 MB | no loss* | — | — |
| ONNX int8 (MinMax, Entropy, Percentile, Conv-only) | 5.0–5.4 MB | 17–24 % | ~18 % | 3.8 ms |

\* measured on 400 images with the 121-class model (float16 78.5 % = float32 78.5 %).

**Findings to discuss:**
- The float32 conversion is **lossless**: identical predictions on all 1,500 images.
- **8-bit quantization breaks EfficientNet.** Its depthwise convolutions, SiLU activations and
  squeeze-and-excitation layers produce activation ranges that 8-bit integers can't represent
  well. This is a known issue and would need *quantization-aware training* (simulating int8
  during training).
- **Float16** halves the size with no accuracy loss, so it's the practical next step if app
  size matters.

---

## 13. Flutter mobile app: `mobile/`

**Flutter** is Google's UI toolkit for building iOS and Android apps from one **Dart** codebase.

### 13.1 How a prediction happens on the phone

```
1. User taps Camera / Gallery           image_picker           (photo file, max 1280 px)
2. Read bytes, decode, EXIF-rotate      image package          (in a background isolate)
3. Resize shorter side → 255            image.copyResize       (average filter ≈ anti-aliasing)
4. Center-crop 224 × 224                image.copyCrop
5. Normalize: (pixel/255 − mean) / std  ImageNet constants from foods.json
6. Build batch [photo, mirrored photo]  Float32List, shape 2 × 3 × 224 × 224 (NCHW)
7. Run the CNN                          flutter_onnxruntime → ONNX Runtime (native)
8. Average the 2 logit vectors → softmax → probabilities for 127 dishes
9. Sort → top-5; look up kcal per serving × portion (foods.json)
10. Show dish, kcal, confidence, alternatives; "Add to today's log"
```

Steps 3–8 copy the Python evaluation pipeline exactly. On a held-out nihari photo, the phone
gave 97.7 % confidence and PyTorch 97.0 %; the small gap comes from resize filters differing
slightly between Dart and Python.

### 13.2 Files and functions

**`lib/main.dart`**
| Name | What it does |
|---|---|
| `main()` | Opens the on-device storage and starts the app |
| `FoodCalorieApp` | `MaterialApp` with light/dark Material 3 theme; home = `HomePage` |

**`lib/classifier.dart`**: on-device inference
| Name | What it does |
|---|---|
| `FoodClass` | One dish from `foods.json` (name, label, kcal/100 g, serving); `kcalPerServing` |
| `OnDeviceClassifier.load()` | Loads `foods.json` and creates the ONNX Runtime session from `assets/model.onnx`, **once** (cached in `_instance`) |
| `OnDeviceClassifier.predict(file, portion)` | Preprocesses in a background isolate (`compute`), builds the input tensor (`OrtValue.fromList`), runs `session.run`, averages the two outputs, applies softmax, returns a `Prediction` |
| `_estimate(probs, portion, k)` | Top-k sorting and calorie maths (same formulas as `src/calories.py`) |
| `_softmax(x)` | Numerically stable softmax (subtracts the max before `exp`) |
| `_preprocess(args)` | Top-level function so it can run in a separate isolate: decode → orientation → resize → crop → normalize → original + mirrored tensor |

**`lib/home_page.dart`**: main screen
| Name | What it does |
|---|---|
| `_pick(source)` | Opens camera or gallery via `image_picker`, then calls `_analyze` |
| `_analyze()` | Runs `OnDeviceClassifier` (offline mode) or `FoodApi` (server mode); handles errors; keeps the user's corrected dish when the portion changes |
| `_addToLog()` | Saves the chosen dish and kcal to today's log |
| `_reset()` | Clears the photo and result |
| `_pickerCard`, `_imageCard`, `_portionCard`, `_errorCard`, `_resultCard`, `_candidateTile` | UI building blocks; tapping a candidate selects it as the correct dish |
| `_TodayCard` | Shows today's total kcal vs the daily goal with a progress bar |

**`lib/settings_page.dart`**
| Name | What it does |
|---|---|
| `initState()` | Loads the on-device model info; tests the server if server mode is on |
| `_test()` | Calls `GET /api/models` and shows connection status |
| `_save()` | Stores mode, server URL, model choice and daily goal |
| `build()` | **On-device (offline)** switch; server URL, model and goal fields |

**`lib/log_page.dart`**: lists today's meals with total; swipe left to delete (`Dismissible`).

**`lib/api.dart`**
| Name | What it does |
|---|---|
| `Candidate`, `Prediction`, `ModelInfo` | Data types shared by offline and server modes (`fromJson` for server responses) |
| `FoodApi.models()` / `FoodApi.predict()` | Optional HTTP client for `server.py` (multipart upload) |
| `_guard()` | Turns network errors into readable messages |

**`lib/store.dart`**
| Name | What it does |
|---|---|
| `LogEntry` | One logged meal (label, kcal, portion, time) |
| `Store` | Wraps `shared_preferences`: `offline`, `serverUrl`, `model`, `dailyGoal`, `log`, `today`, `addEntry`, `removeEntry`; keeps 30 days of history |

### 13.3 Platform configuration

| File | Setting | Why |
|---|---|---|
| `ios/Runner/Info.plist` | `NSCameraUsageDescription`, `NSPhotoLibraryUsageDescription` | iOS requires a reason before using the camera/photos |
| `ios/Runner/Info.plist` | `NSAppTransportSecurity` exceptions | Allows plain-HTTP server mode on a local network |
| `ios/Podfile` | `platform :ios, '16.0'`, `use_frameworks! :linkage => :static` | ONNX Runtime needs iOS 16; its library is static |
| `ios/LocalPods/*.podspec.json` | Local copies of the official `onnxruntime-c` / `onnxruntime-objc` 1.28.0 specs | Microsoft's download server (`download.onnxruntime.ai`) no longer serves these packages. The copies fetch the same build from GitHub, checked against a pinned SHA-256 checksum |
| `android/app/src/main/AndroidManifest.xml` | `INTERNET` permission, `usesCleartextTraffic` | Needed only for the optional server mode |
| `android/app/proguard-rules.pro` | `-keep class ai.onnxruntime.** { *; }` | Release builds shrink code with R8; ONNX Runtime's native code finds its Java classes by name, so they must not be renamed or removed (otherwise the app crashes on the first prediction) |
| `pubspec.yaml` | `assets: model.onnx, foods.json` | Bundles the model inside the app |

### 13.4 Building

- iOS simulator: `flutter build ios --simulator` (tested on iPhone 16 Pro simulator)
- Android APK: `flutter build apk --release --split-per-abi` makes one APK per CPU type; copies are in `release/` (`arm64-v8a` = 64 MB, for almost all phones). Tested offline on an Android 16 arm64 emulator: biryani 98.2 %, nihari 97.8 %

---

## 14. Helper scripts

| File | What it does |
|---|---|
| `run_experiments.sh` | Trains and evaluates all models in sequence: `effnet_desi`, `effnet_20`, `scratch_20`, `effnet_all`, `effnet_pk`; logs to `runs/logs/` |
| `scripts/fetch_openverse.py` | `search()` pages through the Openverse API, `get()` downloads with certificate checking, `main()` saves resized images and writes `attribution.csv` (title, creator, licence, source URL). Anonymous use is limited to about 10 searches per day |

---

## 15. Libraries and their purpose

### Python (training, evaluation, server)

| Library | Purpose in this project |
|---|---|
| **PyTorch** (`torch`) | Deep-learning framework: tensors, automatic differentiation, layers, optimizers, GPU (Apple MPS) |
| **torchvision** | Pretrained models (EfficientNet-B0, ResNet-50, MobileNetV3) and image transforms |
| **datasets** (Hugging Face) | Downloads and caches Food-101 and the Indian food datasets; reads `data/custom` as an image folder |
| **Pillow** (PIL) | Opens and converts images |
| **NumPy** | Array maths (splits, metrics, calorie vectors) |
| **scikit-learn** | Precision/recall/F1, classification report, confusion matrix |
| **pandas** | Saves the per-class report as CSV |
| **matplotlib** | Training curves, confusion matrix, comparison plots |
| **tqdm** | Progress bars during training |
| **onnx** | Validates and saves the exported model |
| **onnxruntime** | Verifies, benchmarks and quantizes the ONNX model |
| **FastAPI** | Web framework for the REST API |
| **uvicorn** | The web server that runs FastAPI |
| **python-multipart** | Lets FastAPI receive uploaded image files |
| **Gradio** | Optional quick demo UI |
| **certifi** | Root certificates for HTTPS downloads on macOS |

### Dart / Flutter (mobile app)

| Package | Purpose |
|---|---|
| **flutter_onnxruntime** | Runs the ONNX model on iOS/Android through native ONNX Runtime |
| **image** | Decodes, rotates, resizes and crops photos in pure Dart (preprocessing) |
| **image_picker** | Opens the camera or photo gallery |
| **shared_preferences** | Stores settings and the meal log on the device |
| **http** | Optional server mode (multipart upload to `server.py`) |
| **flutter_lints / flutter_test** | Code-quality rules and unit tests |

### Web frontend

Plain HTML, CSS and JavaScript (no framework). Browser APIs: `getUserMedia` (camera),
`<canvas>` (capture a frame), `fetch` + `FormData` (upload), drag-and-drop and clipboard paste.

---

## 16. Results

### 16.1 Main experiment: transfer learning vs from scratch (20 Food-101 classes)

| Model | Params | Epochs | Test top-1 | Test top-5 | Macro-F1 | Calorie MAE |
|---|---|---|---|---|---|---|
| **EfficientNet-B0 (pretrained)** | 4.0 M | 8 | **92.5 %** | 99.1 % | 0.924 | 13.1 kcal |
| FoodCNN (from scratch) | 4.9 M | 30 | 48.5 % | 85.0 % | 0.470 | 90.3 kcal |

With a similar number of parameters, transfer learning is nearly **twice as accurate** in about
a quarter of the epochs. The scratch CNN has to learn edges, textures and shapes from about 7k
food photos, while EfficientNet reuses features learned from 1.2M ImageNet images. The scratch
model was still improving at epoch 30, and its training accuracy stayed below validation
accuracy (because of heavy augmentation and dropout), so it is **underfitting** rather than
overfitting. Training curves: `runs/comparison_20/curves.png`.

### 16.2 All trained models

| Model | Data | Dishes | Test top-1 | Test top-5 | Macro-F1 | Calorie MAE |
|---|---|---|---|---|---|---|
| effnet_20 | Food-101 subset | 20 | 92.5 % | 99.1 % | 0.924 | 13.1 kcal |
| scratch_20 | Food-101 subset | 20 | 48.5 % | 85.0 % | 0.470 | 90.3 kcal |
| effnet_desi | Indian datasets | 24 | 92.1 % | 98.4 % | 0.913 | 13.0 kcal |
| effnet_all | Food-101 + desi | 121 | 79.2 % | 94.3 % | 0.791 | 28.9 kcal |
| **effnet_pk** (website + app) | Food-101 + desi + Pakistani custom | **127** | 78.7 % | 94.1 % | 0.791 | 29.8 kcal |

Selected per-dish F1 in `effnet_pk`: biryani 0.92, haleem 0.84, chicken tikka 0.80, paratha
0.78, butter chicken 0.77. Nihari (3/3) and karahi (2/2) were all correct, but their test sets
are too small to rely on.

**Typical confusions:** steak ↔ filet mignon, naan ↔ chapati, biryani ↔ fried rice, pulled-pork
sandwich ↔ hamburger. These pairs usually have similar calories, so the calorie error stays low
even when the label is wrong.

**Hardware:** Apple M2 Pro (PyTorch MPS GPU). About 75 s per epoch for 8k images; about 4 min
per epoch for 27k images.

---

## 17. Limitations and future work

| Limitation | Possible improvement |
|---|---|
| One dish per photo; mixed plates get one label | Multi-label classification or object detection (e.g. YOLO) to find several items |
| Calories per dish type only; portion is set by the user | Portion estimation from depth sensors or a reference object |
| Fixed calorie value per dish (all pizzas = 2 slices ≈ 530 kcal) | Sub-classes (margherita vs loaded pan pizza), or ingredient recognition |
| Nihari/karahi have very few photos | Collect 100+ photos per dish; fine-tune again |
| Missing popular items (zinger/broast, shawarma, paratha roll, nuggets, kebabs, drinks) | Add classes via `data/custom/` |
| Calorie table values are approximate | Cite USDA FoodData Central / Pakistani food-composition tables |
| int8 quantization fails | Quantization-aware training, or ship float16 (8.4 MB, no loss) |
| Unknown dishes still get a (low-confidence) label | "Not food / unknown" class or confidence threshold |
| No explanation of what the CNN looks at | Grad-CAM heat-maps |

---

## 18. How to run everything

```bash
# setup
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# train + evaluate all models (~1.5 h on an M2 Pro)
./run_experiments.sh

# or one model
python train.py --arch efficientnet_b0 --sources food101,desi,custom --balance \
    --max-train-per-class 250 --max-test-per-class 100 --epochs 6 --out runs/effnet_pk
python evaluate.py --ckpt runs/effnet_pk/best.pt
python compare.py runs/effnet_20 runs/scratch_20 --out runs/comparison_20

# classify a photo
python predict.py --ckpt runs/effnet_pk/best.pt photo.jpg --portion 1.5

# website  → http://127.0.0.1:8000
python server.py

# export the model into the mobile app, then build/run it
python export_mobile.py --ckpt runs/effnet_pk/best.pt
cd mobile && flutter run                 # or: flutter build apk --release
```

---

## 19. Glossary of deep-learning terms

| Term | Meaning |
|---|---|
| **CNN** | Convolutional Neural Network: learns small filters that slide over the image to detect patterns, from edges up to whole objects |
| **Convolution** | Multiplying a small filter (e.g. 3×3) with each image patch; one filter produces one feature map |
| **Feature map / channel** | The output of one filter; deeper layers have more channels (32 → 512) |
| **ReLU / SiLU** | Activation functions that add non-linearity (ReLU = max(0, x); EfficientNet uses SiLU) |
| **Batch normalization** | Normalizes layer outputs per batch, which speeds up and stabilizes training |
| **Max pooling** | Keeps the largest value in each 2×2 window, halving width and height |
| **Global average pooling** | Averages each feature map to one number, turning 512×7×7 into 512 |
| **Dropout** | Randomly switches off neurons during training to reduce overfitting |
| **Logits / softmax** | Raw scores per class; softmax turns them into probabilities that sum to 1 |
| **Cross-entropy loss** | Penalizes low probability for the true class |
| **Label smoothing** | Uses 0.9 instead of 1.0 as the target to discourage over-confidence |
| **Backpropagation** | Computes how much each weight contributed to the error (gradients) |
| **AdamW** | Optimizer that adapts the step size per weight, with decoupled weight decay |
| **Learning-rate schedule (OneCycle)** | Warm-up then smooth decay of the learning rate |
| **Epoch / batch** | One pass over the training set / a group of images processed together |
| **Data augmentation** | Random crops, flips and colour changes that create new training variations |
| **Transfer learning** | Starting from a network pretrained on a large dataset (ImageNet) and fine-tuning it |
| **Freezing** | Not updating some layers' weights during training |
| **Overfitting / underfitting** | Memorizing training data / not learning enough |
| **Early stopping** | Stop training when validation accuracy stops improving |
| **Top-k accuracy** | The correct class is among the k most likely predictions |
| **Precision / recall / F1** | Correctness of positive predictions / coverage of real positives / their balance |
| **Confusion matrix** | Table of true vs predicted classes |
| **Test-time augmentation** | Averaging predictions over the image and its mirror |
| **ONNX** | Open, portable file format for neural networks |
| **Quantization** | Storing numbers in fewer bits (int8, float16) to shrink and speed up a model |
| **Calibration** | Measuring activation ranges on sample images before int8 quantization |
| **On-device inference** | Running the model on the phone itself instead of a server |

---

## 20. Suggested presentation outline

1. **Title & problem:** why estimate calories from photos; motivation (diet tracking, local cuisine)
2. **Approach:** classify the dish, then look up calories (diagram from §1)
3. **Datasets:** Food-101 + Indian datasets + our Pakistani collection; label merging; cleaning (§4)
4. **Data pipeline:** splits, augmentation examples, balanced sampling (§5)
5. **CNN fundamentals:** convolution, pooling, BN, dropout (glossary)
6. **Model 1: FoodCNN from scratch:** architecture table (§6.1)
7. **Model 2: transfer learning with EfficientNet-B0:** freezing and two-stage fine-tuning (§6.2)
8. **Training setup:** AdamW, OneCycle, label smoothing, early stopping (§7)
9. **Results: scratch vs transfer:** table + curves (§16.1); underfitting discussion
10. **Scaling to 127 dishes:** per-dish F1, confusion examples (§16.2)
11. **Calorie estimation:** formulas, calorie MAE (§9)
12. **Deployment 1: website:** REST API architecture, live demo (§11)
13. **Deployment 2: offline mobile app:** PyTorch → ONNX → phone, quantization findings (§12–13)
14. **Live demo:** photograph a dish with the app
15. **Limitations & future work** (§17)
16. **Conclusion**
