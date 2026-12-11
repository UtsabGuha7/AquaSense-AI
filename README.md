# AquaSense-AI
### Habitat-Aware Underwater Trash Detection and Environmental Sensitivity Analysis

Python research prototype based on the supplied Narula Institute of Technology paper. **The core deliverable is Stage 2: inspect the transformation from raw pixels to learned feature maps and the final classification vector.** No pretrained underwater task models or real underwater dataset are included; the system will not invent predictions or report unmeasured accuracy.

## Architecture

```
Original underwater RGB image
   |  stage1: resize -> bilateral denoise -> gray-world color correction -> CLAHE
   +-- stage2 classical: RGB / HSV / grayscale, Canny, Sobel, contours, LBP, GLCM
   |                     (diagnostic image maps and numerical descriptors)
   +-- enhanced RGB -> scale [-1,1] -> MobileNetV2-T -> 7x7x1280 -> GAP -> 1280 -> softmax (5)
   +-- enhanced RGB -> scale [-1,1] -> MobileNetV2-H -> 7x7x1280 -> GAP -> 1280 -> softmax (6)
                   stage2 deep: intermediate activation maps and vectors exported
   |  stage4: confidence and margin checks -> HSI -> awareness recommendation
   v  Flask interface / JSON report
```

Classical features are saved for analysis and are **not** concatenated into the MobileNetV2 head. The RGB preprocessing output is the input to the CNN, and its actual pooled 1,280-dimensional deep feature vector feeds the classification head. Canny/GLCM etc. are useful for explaining image characteristics but are not evidence of the object's class. An independently trained hybrid classifier would be a separate experiment.

## 1. Set up on Windows (VS Code)

Install Python 3.11 64-bit. Extract the ZIP, open the `AquaSense-AI` folder in VS Code, then open a PowerShell terminal in that folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To avoid PowerShell activation issues, use `.\.venv\Scripts\python.exe` instead of `python` in the commands below, or activate the environment using `.\.venv\Scripts\Activate.ps1`. On Linux/macOS: `python3 -m venv .venv`, `source .venv/bin/activate`, `python -m pip install -r requirements.txt`.

Default backend: TensorFlow. Alternative tested for core logic: install `requirements-torch.txt` instead and set `$env:KERAS_BACKEND = "torch"` in PowerShell (Linux: `export KERAS_BACKEND=torch`) before starting Python. Do not mix requirements unless you need both. ImageNet weights are downloaded by Keras on the first pretrained run; internet access is needed. CPU training works but is slower; use `--batch-size 8` or a cloud GPU if memory is limited. Use the same backend and compatible dependency versions for training and deployment.

## 2. Run Stage 2 before you collect a dataset

A synthetic test pattern and its actual OpenCV output are bundled in `examples/`. It is an illustration, not underwater training data or a prediction result. Replace it with a real image for meaningful analysis.

```powershell
python -m stage2.extract_features --image examples/synthetic_underwater.png --out outputs/stage2 --classical-only
```

Then extract actual intermediate CNN features using the ImageNet backbone:

```powershell
python -m stage2.extract_features --image examples/synthetic_underwater.png --out outputs/deep_example --task trash
```

The second command downloads pretrained ImageNet weights; the underwater head is not trained, so this command exports features only, not task labels. For a fully offline software smoke test add `--random-weights`; such activations are not learned features and must not be used for scientific interpretation.

To export the complete spatial-layer sequence rather than eight representative checkpoints:

```powershell
python -m stage2.extract_features --image examples/synthetic_underwater.png --out outputs/all_layers --all-layers
```

Add `--save-raw` if you also need the complete activation tensors (NPZ; potentially large). Use a new output folder for each run so stale files are not confused with new results.

### What Stage 2 produces

| Output | Meaning |
|---|---|
| `01_resized.png` ... `05_model_input.png` | Five preprocessing images |
| `06_gray.png` ... `16_lbp.png` | Color channels, edges, contour overlay, texture map |
| `classical_features.json` | RGB/HSV histograms, edge density, gradient, contour area, LBP and GLCM texture |
| `deep/*.png` | Actual activation channels from CNN layers; each channel independently normalized for display |
| `deep/layer_summary.csv` | Layer names, dimensions and activation statistics |
| `deep/deep_vector.npy` and `.csv` | 1280 pooled CNN features, in classifier input order |
| `provenance.json` | Task, weights provenance, mode, number of layers and vector length |

### MobileNetV2 checkpoints

| Layer | Shape (H x W x C) | What to inspect |
|---|---:|---|
| Conv1_relu | 112 x 112 x 32 | Early color/edge responses |
| expanded_conv_project_BN | 112 x 112 x 16 | First bottleneck projection |
| block_2_add | 56 x 56 x 24 | Early residual features |
| block_5_add | 28 x 28 x 32 | Intermediate spatial patterns |
| block_9_add | 14 x 14 x 64 | Larger combinations |
| block_12_add | 14 x 14 x 96 | Deeper representations |
| block_15_add | 7 x 7 x 160 | Deep compressed features |
| out_relu | 7 x 7 x 1280 | Final spatial representation |
| deep_vector | 1280 | Global average pooled vector passed to task head |

These are interpretation guidelines, not guaranteed semantic labels for individual channels. Stage 2 reads the same weights and preprocessing as the trained task model if `--model` is supplied.

## 3. Prepare real underwater data

Copy **manually verified, licensed** images into the existing `dataset/raw/trash/` and `dataset/raw/habitat/` class folders. See `dataset/README.md` for details. The paper describes 5,500 trash and 4,076 habitat images, but the original datasets were not supplied. A folder of unrelated example photographs is not a substitute.

```powershell
python -m training.prepare_dataset --task both
```

This creates `dataset/trash_manifest.csv` and `dataset/habitat_manifest.csv` with a reproducible per-class approximate 76% train, 19% validation, 5% test split. At least three unique images per class are required to make all three splits possible, but that is a code minimum only, not scientifically adequate. Exact decoded duplicates are removed, and conflicting duplicate labels raise an error. **For scientific evaluation**, assign all images from the same dive, video, location or near-duplicate family to one split by editing the manifests before training; this default image-level split cannot guarantee scene independence. Do not inspect or tune on the final test set. Record source IDs, sites, licenses and annotation decisions.

## 4. Train both classifiers

```powershell
python -m training.train --task both --epochs 15 --batch-size 8
```

The paper uses 224x224, batch 32, 15 epochs. Batch 8 is suggested for memory-limited local CPU; omit `--batch-size 8` to use 32. Default transfer learning uses ImageNet initialization and a frozen backbone, Adam (0.001), sparse categorical cross entropy, random horizontal flips and small rotations for training only, validation-loss checkpointing, and learning-rate reduction. Optional `--fine-tune 5` unfreezes the top 30 backbone layers except batch normalization at 0.00001, keeping the best validation-loss checkpoint. Use `--mode raw` to compare no enhancement with enhanced input, and `--output models/raw` to separate experiment files. No task labels are generated until task training has been completed.

Output: `models/trash.keras`, `models/habitat.keras`, matching metadata JSON and training histories. Native `.keras` is used rather than pickle for safe, portable Keras serialization. This differs from the paper's `.pkl` description. Only load trusted model files.

## 5. Evaluate and extract trained features

```powershell
python -m training.evaluate --task both
python -m stage2.extract_features --image path/to/underwater.jpg --task trash --model models/trash.keras --out outputs/trash_features --all-layers
python -m stage2.extract_features --image path/to/underwater.jpg --task habitat --model models/habitat.keras --out outputs/habitat_features
python predict.py --image path/to/underwater.jpg
```

`outputs/evaluation/` receives test-set accuracy, precision, recall, F1, support and confusion matrices. `outputs/prediction.json` contains both predictions, softmax confidence scores, all class probabilities and sensitivity analysis. The paper's 96.4% and 98.6% figures are not reproduced or claimed by this package. Softmax scores are not calibrated probabilities of correctness. For an enhancement ablation use identical manifests for raw and enhanced training, compare held-out results only after selecting a protocol, and report differences rather than assuming enhancement helps.

## 6. Run the Flask web app

```powershell
python -m web.app
```

Visit http://127.0.0.1:5000 in your browser. The web interface runs classical preprocessing and feature preview immediately; after both trained models and metadata are present, it reports predictions and HSI. Check the activation-map option to see actual intermediate CNN outputs for both tasks. Restart the app after replacing model files. The app is a local development server, not hardened for public deployment. API endpoint: `POST /api/analyze` with multipart field `image` and optional `deep=on`.

## 7. Environmental interpretation

`HSI = trash_weight × habitat_weight / 25 × 100`. The draft weights and confidence thresholds in `stage4/rules.json` are configurable, not expert-validated. Algorithm 1 (paper page 3) has four bands: Low [0,25), Moderate [25,50), High [50,75), Critical [75,100]. Page 5 instead describes three bands; we chose Algorithm 1. Example: plastic (4) × coral (5) = 20 → HSI 80, Critical, only if predictions are accepted. An uncertain class or small top-two margin triggers manual review and withholds the HSI. No-trash yields HSI 0 after both labels pass confidence checks. HSI is a heuristic indicator and must not be treated as ecological damage probability.

## 8. Tests

```powershell
python -m pytest -q
```

Core tests cover preprocessing, feature export, dataset deduplication, every rule combination, real MobileNetV2 checkpoint outputs, the equality of the classification head output when fed the extracted vector, and model serialization. Flask integration is tested only if installed. In the authoring environment the Keras torch backend was available; TensorFlow and Flask were not installed. Four core tests passed, Flask test skipped. A separate one-epoch training/evaluation and CNN preview smoke test on temporary synthetic random data also passed; temporary metrics and models were discarded. See `docs/VALIDATION.md`. No real dataset, downloaded ImageNet weights or ecological validation were available in that environment.

## References and scope

- Supplied manuscript: *Habitat-Aware Underwater Trash Detection and Environmental Sensitivity Analysis*, pages 3–5 (architecture and HSI), including the figures showing training and Flask deployment.
- Reference repository: https://github.com/MrSubha420/leaf_disease_project — folder structure includes `stage1` and `stage2`; Stage 2 contents could not be retrieved and the README is empty. All code here is independently implemented; no inaccessible code is claimed to be copied.
- Keras MobileNetV2: https://keras.io/api/applications/mobilenet/#mobilenetv2-function
- Sandler et al., MobileNetV2 (CVPR 2018).

Current scope is image-level single-dominant-class classification, **not** bounding-box detection, segmentation, or proof of ecological harm. Multi-object and mixed habitats, field validation, group-separated data splits, and Grad-CAM are future improvements. The layer montages are activations, not Grad-CAM or an object mask.
