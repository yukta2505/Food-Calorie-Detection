# Food Calorie Detection (Food-101 + EfficientNetB0)

This repo contains a notebook-driven project that:

1. Trains an image classifier on **Food-101** (101 classes) using **EfficientNetB0 transfer learning** (Phase 1 + Phase 2).
2. Converts the predicted food class into an **estimated calorie value** using a **calories-per-100g lookup** (CSV + manual overrides).
3. Adds **Grad-CAM explainability** to visualize which image regions drive the prediction.
4. (Phase 4) Wraps the model in a small **Gradio** demo where the user uploads an image and selects a portion size in grams.

> Important: the notebooks are written for **Kaggle** and use `/kaggle/input/...` paths. If you run locally, you must change those paths to match your local dataset/model locations.

## Repository contents

- `phase-1-and-phase-2.ipynb` -- Day 1 dataset prep + Day 2 training (Phase 1/2).
- `phase-3.ipynb` -- Phase 3 / Day 3 final evaluation (metrics, Grad-CAM, calorie MAE/RMSE, report artifacts).
- `phase-4.ipynb` -- Phase 4 Gradio demo notebook.
- `best_model.h5` -- a saved fine-tuned model checkpoint (HDF5).
- `best_phase1 (1).h5` -- a saved Phase 1 checkpoint (frozen-base training).
- `class_map.json` -- index -> class name mapping used for decoding predictions.
- `class_distribution.png` -- an example artifact produced during Day 1 EDA.
- `scripts/wordcloud_from_model.py` -- generates a word cloud from class names or model predictions.

## Word cloud (classes / predictions)

If you want a **word cloud** for this model (or any other classifier where you have a `class_map.json`), run:

```bash
pip install wordcloud matplotlib pillow
python scripts/wordcloud_from_model.py --mode classnames --class-map class_map.json --out food101_wordcloud.png
```

To weight the word cloud by **what the model predicts** on a folder of images:

```bash
pip install tensorflow numpy pillow wordcloud matplotlib
python scripts/wordcloud_from_model.py --mode predictions --model best_model.h5 --class-map class_map.json --images-dir path/to/images --out prediction_wordcloud.png
```

## Datasets expected by the notebooks (Kaggle)

Across the notebooks you'll see these inputs referenced:

- **Food-101 images** (folder-per-class layout)
  - Example paths used:
    - `/kaggle/input/datasets/dansbecker/food-101/food-101/food-101/images`
    - `/kaggle/input/food-101/food-101/food-101/images`
- **Calories per 100g CSV**
  - Example path used: `/kaggle/input/.../calories.csv`
- A dataset containing a trained model file:
  - `best_model.h5` packaged in a Kaggle dataset (the Phase 3 / Day 3 notebook searches `/kaggle/input` for it).

## How the pipeline works (high level)

1. **Food classification**: an EfficientNetB0-based CNN predicts one of the 101 Food-101 classes.
2. **Calorie lookup**: the predicted class name is mapped to **kcal per 100g** using:
   - a CSV lookup (after name normalization), plus
   - a large manual dictionary for Food-101 classes that don't match the CSV.
3. **Portion-aware estimate**: calories for a chosen portion are computed as:
   - `estimated_kcal = kcal_per_100g * portion_g / 100`
4. **Explainability (Grad-CAM)**: gradients are used to build a heatmap over the last conv layer to show where the model "looked".

---

# Phase-by-phase / day-by-day notebook walkthrough

## `phase-1-and-phase-2.ipynb` -- Day 1 + Day 2 (Phase 1 & Phase 2 training)

This notebook contains two big blocks: "Day 1" (dataset + calorie mapping + generators) and "Day 2" (model build + training in two phases).

### Day 1: dataset setup, exploration, and calorie mapping

**1) Imports + environment checks**

- Imports TensorFlow/Keras, data utilities (NumPy/Pandas), plotting (Matplotlib/Seaborn).
- Checks GPU availability via `tf.config.list_physical_devices('GPU')`.

**2) Dataset paths + basic sanity checks**

- Defines key constants like:
  - `FOOD101_PATH` (root folder where each class is a directory)
  - `CALORIES_CSV`
  - `IMG_SIZE = (224, 224)`, `BATCH_SIZE = 32`, `NUM_CLASSES = 101`, `SEED = 42`
- Verifies the paths exist and lists classes.
- Removes hidden/system entries by filtering for directories (this avoids the ".DS_Store counted as a class" issue).

**3) EDA: class counts and sample images**

- Counts images per class, summarizes totals, and plots a bar chart (top 20 classes).
- Samples a few random classes and plots example images in a grid.
- Saves report-ready artifacts (examples include `class_distribution.png`, `sample_images.png`).

**4) Day 1 training/validation generators (with augmentation)**

- Builds `ImageDataGenerator` pipelines using a `validation_split=0.2`.
- Uses augmentation (rotation/shift/zoom/flip/brightness, etc.) for the training subset.
- Produces `train_generator` and `val_generator` via `flow_from_directory(...)`.
- Saves a `class_map.json` mapping index -> class folder name (used later to decode predictions).

**5) Build a calories-per-100g map for Food-101 classes**

- Loads `calories.csv` using Pandas.
- Identifies the "food name" column and "calories" column by searching headers.
- Normalizes strings (lowercase, strip, replace spaces/hyphens with underscores) to match Food-101 class naming.
- Converts calorie values to numeric by extracting digits with a regex.
- Builds a `food101_calorie_map` dictionary by:
  - using CSV values when available,
  - otherwise falling back to a large manual dict (approximate per-100g values),
  - otherwise falling back to a median default (e.g. 214 kcal/100g).
- Saves the mapping as `food101_calorie_map.json`.
- Plots the calorie distribution and a "top 15 highest-calorie foods" bar chart.

**6) Download/preview base model**

- Instantiates `EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))`.
- This "pre-downloads" ImageNet weights in Kaggle and prints base model details.

### Day 2: EfficientNetB0 model + two-phase training

**1) Configuration for Phase 1 and Phase 2**

- Defines hyperparameters:
  - Phase 1 (frozen base): `PHASE1_EPOCHS = 5`, `PHASE1_LR = 1e-3`
  - Phase 2 (fine-tune): `PHASE2_EPOCHS = 15`, `PHASE2_LR = 1e-5`, `UNFREEZE_LAYERS = 30`

**2) Data pipeline adjustment for EfficientNetB0**

- Important change: it removes `rescale=1./255`.
- EfficientNet preprocessing is applied inside the model via:
  - `tf.keras.applications.efficientnet.preprocess_input(inputs)`
- The generators therefore yield raw `0..255` pixel images (augmentation still applies).

**3) Model architecture (`build_model`)**

- Creates an EfficientNetB0 base (`include_top=False`) and freezes it for Phase 1.
- Adds a custom classification head:
  - GlobalAveragePooling2D -> BatchNormalization
  - Dense(256, relu) + Dropout
  - Dense(128, relu) + Dropout
  - Dense(101, softmax)

**4) Phase 1: train the custom head with frozen base**

- Compiles with Adam + categorical crossentropy and tracks:
  - `accuracy`
  - `TopKCategoricalAccuracy(k=5)` (top-5 accuracy)
- Uses callbacks like:
  - `ModelCheckpoint('best_phase1.h5', monitor='val_accuracy', save_best_only=True)`
  - `EarlyStopping(..., restore_best_weights=True)`
  - `ReduceLROnPlateau(...)`
  - `CSVLogger('phase1_log.csv')`
- Trains for 5 epochs and prints best validation accuracy/top-5 at the end of Phase 1.

**5) Phase 2: fine-tune the last layers of EfficientNetB0**

- Sets `base_model.trainable = True`, then freezes everything except the last `UNFREEZE_LAYERS` layers:
  - `for layer in base_model.layers[:-UNFREEZE_LAYERS]: layer.trainable = False`
- Recompiles with a much smaller learning rate (`1e-5`).
- Uses `ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True)` to keep the best fine-tuned checkpoint.

**6) Training curves + predictions for reporting**

- Combines Phase 1 + Phase 2 histories (so plots show exactly where fine-tuning begins).
- Saves report artifacts like:
  - `training_curves.png`
  - `sample_predictions.png`
  - `training_history.csv`
- Prints a Day 2 summary including best val accuracy and best val top-5 accuracy.
- Accuracy values captured in the notebook output:
  - Phase 1 best `val_accuracy`: **0.6305 (63.05%)**, best `val_top5_acc`: **0.8563 (85.63%)**
  - Phase 2 best `val_accuracy`: **0.6841 (68.41%)**, best `val_top5_acc`: **0.8867 (88.67%)**

---

## `phase-3.ipynb` -- Phase 3 / Day 3 (final evaluation + explainability + calorie error)

This notebook is a "clean" evaluation/report notebook: it loads a trained model, evaluates classification quality, visualizes explainability, and measures calorie-estimation error.

### 1) Load the model robustly

- Walks through `/kaggle/input` to find `best_model.h5`.
- Loads the FULL model with `keras.models.load_model(...)` (not `load_weights`) to avoid shape mismatch issues.
- Compiles the model for evaluation with:
  - `accuracy`
  - `TopKCategoricalAccuracy(k=5, name='top5_acc')`

### 2) Build a validation-only generator + class index mapping

- Creates `val_generator = ImageDataGenerator(validation_split=0.2).flow_from_directory(..., subset='validation', shuffle=False)`.
- Builds and saves `idx_to_class` as `class_map.json`.
- Enumerates class folders for sampling and visualization.

### 3) Create `food101_calorie_map.json` (CSV + manual + fallback)

- Reads `calories.csv`, finds the relevant columns by name pattern, and normalizes food names.
- Builds:
  - `csv_lookup` from the CSV
  - `MANUAL` dict for Food-101 classes (approximate kcal/100g)
  - A final `calorie_map` with a default fallback (214 kcal/100g)
- Saves it to `food101_calorie_map.json`.

### 4) Classification evaluation

- Computes predicted probabilities for the full validation generator:
  - `y_pred_probs = model.predict(val_generator)`
- Calculates:
  - **Top-1 accuracy** (argmax match)
  - **Top-5 accuracy** (true label appears in the top 5 probabilities)
- Accuracy values captured in the notebook output:
  - **Top-1 Accuracy: 60.77%**
  - **Top-5 Accuracy: 84.05%**

### 5) Per-class accuracy (confusion-matrix-derived)

- Builds a confusion matrix and computes per-class accuracy as:
  - `diag(confusion_matrix) / row_sums`
- Visualizes "20 hardest" and "20 easiest" classes and saves:
  - `per_class_accuracy.png`

### 6) Grad-CAM explainability

- Implements:
  - `get_last_conv_layer(model)` to auto-detect the last conv layer (more robust than hard-coding)
  - `make_gradcam(...)` to compute and overlay the heatmap on the input image
- Samples random classes and produces a grid of originals vs Grad-CAM overlays (report artifact).

### 7) Calorie estimation + MAE/RMSE on a sampled set

- Defines `predict_calories(img_path, portion_g=150)`:
  - loads + resizes image
  - predicts probabilities
  - returns top-3 classes with confidence plus calorie estimates using the `calorie_map`
- Estimates calorie error for a fixed portion (150g) across a sample (e.g., 40 classes x 5 images = ~200 images):
  - MAE and RMSE are computed on absolute kcal error
- Error values captured in the notebook output (150g portion, ~200 images):
  - **MAE: ±46.0 kcal**
  - **RMSE: ±104.1 kcal**
  - The notebook also reports **MAE when classification correct: ±0.0 kcal (n=129)** and **MAE when wrong: ±129.5 kcal (n=71)** (because "true calories" are taken from the class-level calorie map).
- Saves a row-wise CSV of results:
  - `calorie_predictions.csv`

### 8) Final qualitative grid + outputs

- Creates a 3x3 "final predictions" grid (true label vs predicted label + kcal) and saves:
  - `final_predictions_grid.png`
- Saves the model again as:
  - `food_calorie_final_model.h5`
- Writes a consolidated report-style text file:
  - `results_summary.txt`

---

## `phase-4.ipynb` -- Phase 4 (Gradio demo)

This notebook turns the trained model into a simple interactive demo.

### What it does

- Installs Gradio (`pip install gradio` in the notebook).
- Loads:
  - a trained model (Kaggle path in the notebook),
  - `class_map.json` (index -> class mapping),
  - a `calorie_map` dictionary (the same idea as Day 3).
- Defines `predict(image, portion_grams)`:
  - resizes to 224x224,
  - runs `model.predict`,
  - decodes class name + confidence,
  - computes calories from the portion slider.
- Creates a `gr.Interface` with:
  - image upload input,
  - a portion-size slider (grams),
  - a textbox output,
  - `demo.launch(share=True)` to generate a public link in Kaggle.

---

# What research/engineering gap this project fills

Many "food recognition" demos stop at **classification**. This work builds a more end-to-end story:

- **Connects recognition -> nutrition proxy**: maps model output to calories per 100g and supports portion-based scaling.
- **Improves interpretability**: adds Grad-CAM to visualize evidence used for predictions (useful for a report/defense).
- **Provides report artifacts**: per-class accuracy plots, prediction grids, and a CSV of calorie estimation errors.
- **Deploys a lightweight UI**: a simple Gradio interface that demonstrates the pipeline interactively.

# Known limitations and future improvements (research gaps remaining)

- **Portion size is user-provided**, not estimated from the image (no scale/reference object, no depth reasoning).
- **Single-food assumption**: Food-101 images typically contain one dominant item; multi-item plates aren't handled.
- **Calories are class-level approximations**: calorie values are not measured per image and may not match the actual recipe.
- **Name matching is brittle**: the CSV may not align with Food-101 naming, causing heavy reliance on manual overrides.
- **Domain shift**: performance on real-world phone photos may differ from Food-101.
- **No uncertainty/calibration**: confidence is taken directly from softmax probability.
- **No detection/segmentation**: no localization of food items beyond Grad-CAM visualization.

## Suggested next steps (if you want to extend it)

- Add **object detection/segmentation** to support multiple foods per image.
- Learn or infer **portion size automatically** (depth + reference objects + segmentation area).
- Replace manual calories with a vetted nutrition database and add **unit tests** for name normalization/mapping.
- Evaluate on a more "in-the-wild" dataset and add robustness checks (lighting, occlusion, background).



