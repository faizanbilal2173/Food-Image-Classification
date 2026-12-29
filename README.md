# Food Image Classification with Calorie Estimation

Course project: Artificial Neural Networks & Deep Learning
Domain: computer vision · Network type: Convolutional Neural Network (CNN)

A CNN recognises the dish in a photo (101 international dishes from **Food-101** plus 20
Pakistani/Indian dishes), then a
nutrition lookup turns the prediction into a calorie estimate for a typical
serving, scaled by a portion size the user picks.

```
photo ──► CNN ──► softmax over 101 dishes ──► calorie table ──► kcal estimate
                     (p₁ … p₁₀₁)               (kcal/100 g,      top-1 and
                                                serving size)    probability-weighted
```

## Datasets

Choose with `--sources` (comma-separated). All are downloaded from Hugging Face on first use
into `~/.cache/huggingface`.

| Source | Contents | Size |
|---|---|---|
| `food101` | [Food-101](https://huggingface.co/datasets/ethz/food101) (Bossard et al., ECCV 2014): 101 international dishes, 750 train / 250 test images each | ~5 GB |
| `desi` | Pakistani/Indian dishes merged from [rajistics/indian_food_images](https://huggingface.co/datasets/rajistics/indian_food_images) (20 classes) and [bharat-raghunathan/indian-foods-dataset](https://huggingface.co/datasets/bharat-raghunathan/indian-foods-dataset) (15 classes), label names unified | ~2.4 GB |
| `custom` | Pakistani dishes and your own photos in `data/custom/<dish_name>/*.jpg` | ~60 MB |

`desi` adds 20 dishes: biryani, chai, chapati, chole bhature, dabeli, dal, dhokla, dosa, idli,
jalebi, kathi roll, kofta, kulfi, momos, naan, pakora, pani puri, paneer curry, pav bhaji,
vada pav. Classes that appear in more than one dataset merge into one label: butter naan
becomes naan, pakode becomes pakora, burger becomes Food-101's hamburger, and samosa, pizza and
fried rice merge with Food-101.

**Pakistani dishes in `data/custom/`** (credits in `data/custom/ATTRIBUTION.csv`):

| Dish | Images | Source |
|---|---|---|
| haleem | 110 | Kaggle [Pakistani Dishes Dataset](https://www.kaggle.com/datasets/useractivated/dataset) (100 original photos; its augmented copies are left out to avoid train/test leakage) + 10 CC-licensed photos from Openverse |
| chicken_tikka, butter_chicken, paratha | 100 each | Kaggle Pakistani Dishes Dataset |
| biryani, chapati, samosa, chai | +100 each | Kaggle Pakistani Dishes Dataset, merged into the existing classes |
| nihari | 13 | CC-licensed photos (Wikimedia Commons / Flickr) via [Openverse](https://openverse.org), reviewed by hand |
| karahi | 11 | same as nihari |

No public dataset has nihari or karahi, so those classes are small. Results for them are
indicative only (2–3 test images each). To strengthen them:
- run `python scripts/fetch_openverse.py nihari "nihari" "nalli nihari" --out data/custom_raw/nihari`
  again. Anonymous Openverse access allows about 10 searches per day; a free API key raises
  that. Then review the images and copy the good ones into `data/custom/nihari/`.
- or add your own photos: any `data/custom/<dish>/*.jpg` folder becomes a class. Add a
  matching row to `data/calories.csv`.

Then retrain with `--sources food101,desi,custom --balance`. `--balance` samples rare classes
more often.

| Split | Source | Use |
|---|---|---|
| train | 90 % of each source's train split (stratified) | fit weights |
| val | 10 % of train | model selection, early stopping |
| test | each source's official test split (20 % carved out for `custom`) | final evaluation only |

Calories come from [`data/calories.csv`](data/calories.csv): approximate reference values
(kcal per 100 g and a typical serving) for every dish. They are typical averages, not
measurements. Check or replace them against USDA FoodData Central (or a Pakistani food
composition table for local dishes) if your report needs cited figures.

## Models

| `--arch` | Description | Params |
|---|---|---|
| `scratch` | **FoodCNN**: 5 blocks of [Conv3×3–BN–ReLU]×2 + MaxPool + Dropout, global average pooling, 2-layer MLP head | ~4.9 M |
| `efficientnet_b0` | ImageNet-pretrained EfficientNet-B0, new head (transfer learning) | ~4.1 M |
| `resnet50` | ImageNet-pretrained ResNet-50, new head | ~23.7 M |
| `mobilenet_v3` | ImageNet-pretrained MobileNetV3-Large, new head | ~4.3 M |

Training setup: AdamW, one-cycle LR schedule, label smoothing 0.1, gradient clipping, data
augmentation (random resized crop, flip, rotation, colour jitter, random erasing), early
stopping on validation accuracy. Transfer models first train only the new head
(`--freeze-epochs`), then fine-tune the whole network with a 10× lower backbone LR.

The main experiment compares a CNN built from scratch with transfer learning.

## Setup

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

On Apple Silicon the code uses the GPU through PyTorch MPS. On NVIDIA it uses CUDA.

## Usage

**Run every experiment** (local-dish model, 20-class EfficientNet vs scratch, combined
121-dish model), evaluating each one. Logs go to `runs/logs/`:

```bash
./run_experiments.sh
```

Or run the steps yourself:

**1. 20-class comparison: transfer learning vs from scratch**

```bash
python train.py --arch efficientnet_b0 --num-classes 20 --max-train-per-class 400 --epochs 8 --out runs/effnet_20
```
```bash
python train.py --arch scratch --num-classes 20 --max-train-per-class 400 --epochs 30 --lr 2e-3 --patience 8 --out runs/scratch_20
```

**2. Local dishes only, or everything combined**

```bash
python train.py --arch efficientnet_b0 --sources desi --epochs 6 --out runs/effnet_desi
```
```bash
python train.py --arch efficientnet_b0 --sources food101,desi --max-train-per-class 250 --epochs 6 --out runs/effnet_all
```

**3. Evaluate** (accuracy, top-5, macro-F1, confusion matrix, calorie error):

```bash
python evaluate.py --ckpt runs/effnet_20/best.pt
```

**4. Predict a photo from the command line**:

```bash
python predict.py --ckpt runs/effnet_desi/best.pt my_lunch.jpg --portion 1.5
```

**5. Website** (upload, drag-and-drop, paste, or capture from the camera), at http://127.0.0.1:8000:

```bash
python server.py
```

The page lists every trained model in `runs/` and uses the one that knows the most dishes by
default. To open it from a phone on the same Wi-Fi, run `python server.py --host 0.0.0.0` and
visit `http://<your-mac-ip>:8000`. Phone browsers allow the live camera only on https or
localhost pages, but the **Open phone camera** button works on plain http too. For a quick
Gradio demo instead, run `python app.py`.

**6. Mobile app** (Flutter, iOS and Android). Runs the CNN **offline on the phone**; see [mobile/README.md](mobile/README.md).
After training a new model, export it into the app first:

```bash
python export_mobile.py --ckpt runs/effnet_pk/best.pt
```

Then run the app:

```bash
cd mobile && flutter run
```

Each run directory holds `best.pt`, `history.json`, `training_curves.png`,
`summary.json`, and, after `evaluate.py`, `test_metrics.json`,
`classification_report.csv` and `confusion_matrix.png`.

## Results

Trained on an Apple M2 Pro (PyTorch MPS), 224×224 input. Calorie MAE is per standard serving,
compared with the calorie value of the true dish.

**Main experiment: 20 Food-101 classes, transfer learning vs from scratch** (360 train images per class, 250 test)

| Model | Params | Epochs | Test top-1 | Test top-5 | Macro-F1 | Calorie MAE |
|---|---|---|---|---|---|---|
| EfficientNet-B0 (ImageNet-pretrained) | 4.0 M | 8 | **92.5 %** | 99.1 % | 0.924 | 13.1 kcal |
| FoodCNN (from scratch) | 4.9 M | 30 | 48.5 % | 85.0 % | 0.470 | 90.3 kcal |

![20-class curves](runs/comparison_20/curves.png)

With about the same number of parameters, the pretrained network is almost twice as accurate
after a quarter of the epochs. It reuses edge, texture and shape features learned from
1.2 M ImageNet images, while the scratch CNN must learn them from about 7 k food photos. The
scratch model is still improving at epoch 30, and its training accuracy stays below
validation accuracy (heavy augmentation and dropout), so it is underfitting. More epochs or
data would help it.

**Website models**

| Model | Dishes | Test top-1 | Test top-5 | Macro-F1 | Calorie MAE |
|---|---|---|---|---|---|
| EfficientNet-B0, desi only | 24 | 92.1 % | 98.4 % | 0.913 | 13.0 kcal |
| EfficientNet-B0, Food-101 + desi | 121 | 79.2 % | 94.3 % | 0.791 | 28.9 kcal |
| EfficientNet-B0, Food-101 + desi + Pakistani custom (website default and in the app) | 127 | 78.7 % | 94.1 % | 0.791 | 29.8 kcal |

In the 121-dish model the South Asian dishes average 0.87 F1. The weakest are kulfi (0.69),
chapati and momos (0.79). Most errors are between visually similar dishes: steak vs filet
mignon, naan vs chapati, biryani vs fried rice. Because those pairs usually have similar
calories, calorie error stays low even when the label is wrong.

Reproduce with `./run_experiments.sh`, then
`python compare.py runs/effnet_20 runs/scratch_20 --out runs/comparison_20`.

## Calorie estimation

* **Top-1 estimate**: kcal per serving of the most likely dish × portion.
* **Probability-weighted estimate**: Σ p(dish | image) · kcal(dish) × portion. It hedges when
  the model is unsure between dishes with very different calorie counts.
* **Metric**: calorie MAE (kcal per serving) between the estimate and the calorie value of the
  *true* class, reported alongside classification accuracy in `evaluate.py`.

## Limitations

* The model estimates calories from the dish type only. It cannot see portion size, recipe or
  hidden ingredients (oil, sauces), which is why the portion slider exists.
* One dish per image. Mixed plates get the single most likely label.
* Food-101 training labels contain some noise on purpose (from the dataset authors).

Possible extensions: portion estimation from depth or a reference object, multi-label
recognition for mixed plates, Grad-CAM visualisations of what the CNN looks at, a mobile app
using the MobileNetV3 model.

## Project structure

```
data/calories.csv     per-class kcal/100 g and serving size
src/data.py           multi-source loading (Food-101, desi, custom), splits, augmentation
src/models.py         FoodCNN (from scratch) + transfer-learning backbones
src/engine.py         train / eval loops
src/calories.py       calorie lookup and estimation
src/utils.py          device, seeding, metrics, plots
web/                  website frontend (HTML/CSS/JS, upload + camera)
mobile/               Flutter app, offline on-device inference (ONNX Runtime); see mobile/README.md
export_mobile.py      PyTorch -> ONNX export + float32/int8 comparison for the app
scripts/fetch_openverse.py  download CC-licensed dish photos with attribution
server.py             FastAPI backend for the website (/api/predict)
train.py  evaluate.py  predict.py  app.py  run_experiments.sh
```
