# Prostate MRI Segmentation - U-Net Baseline

This repository contains the codebase to test, evaluate, and eventually train a standard U-Net on MRI slices for organ (prostate) segmentation.

## Setup Instructions

1. **Python Environment:** It is highly recommended to use a virtual environment.
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Zero-Shot Evaluation

To see how an untrained, randomly initialized U-Net performs as an absolute baseline, run the evaluation script:

```bash
python evaluate_pretrained.py
```

### Script Arguments
- `--data-dir`: The path containing the validation `.npz` files (default is `data/prostate_npz/prostate_npz_val`).
- `--model-version`: An identifier/name for this run (default is `baseline_untrained`).
- `--log-file`: The `.csv` file where the Dice score will be appended for benchmarking (default is `benchmark_results.csv`).

## Benchmarking Output
Running `evaluate_pretrained.py` automatically appends the resulting Dice Score to the `benchmark_results.csv` file. 

To run it and log it as a specific version:
```bash
python evaluate_pretrained.py --model-version "baseline_v2"
```

To run the best model on the validation set:
```bash
python evaluate_pretrained.py --weights checkpoints/best_metric_model.pth --model-version "my_best_model"
```

## Visualizing the Output (Batch)

To see the original MRI next to the Ground Truth Mask and the Model's prediction, run the visualization script:

```bash
python visualize_predictions.py

python visualize_predictions.py --weights checkpoints/best_metric_model.pth
```

This will select 3 random slices from the validation set and save the graphic comparisons to the `visualizations/` folder.

## Live Prediction (Interactive)

To load your best model and run a full evaluation on a specific MRI slice on the fly (or a random one if you don't provide a path), you can use the live prediction script. This will output the loss, the 6 discrete class Dice scores, and a side-by-side PNG with a color legend!

**Run on a random validation slice:**
```bash
python live_prediction.py
```

**Run on a specific MRI slice:**
```bash
python live_prediction.py --image data/prostate_npz/prostate_npz_val/ProstateDx-01-0058_slice0010.npz
```

The resulting layout with the legend will automatically be saved to the `visualizations/live_evaluations/` folder.

## Training the Model

To begin training (or fine-tuning) the U-Net model on your machine, run the training script. This script will automatically utilize Apple Silicon GPU acceleration (MPS) if available, or CUDA/CPU.

```bash
python train.py --epochs 10 --batch-size 8

python train.py --epochs 50 --batch-size 16
```

### Quick Testing / Prototyping
Medical images take a long time to train. If you want to quickly test that the training pipeline runs without errors on your local machine, use the `--limit-samples` flag:

```bash
python train.py --limit-samples 50 --epochs 2
```

As the model trains, it will evaluate itself against the `prostate_npz_val` dataset at the end of every epoch. The model that achieves the highest Dice score will automatically be saved to `checkpoints/best_metric_model.pth`.

## Cloud Training (Google Colab / External GPU)

Training the full dataset for 50+ epochs on a local machine can be slow. If you want to use a free cloud GPU like Google Colab, a zip bundle has been prepared for you!

1. Upload the `colab_training_bundle.zip` file to your Google Drive.
2. Open Google Colab and create a new notebook.
3. Go to `Runtime` -> `Change runtime type` and select `T4 GPU` (or better).
4. Run the following cells to mount your drive, unzip the project, install dependencies, and start training:

```python
# Cell 1: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
```

```bash
# Cell 2: Unzip the bundle and install requirements
!unzip -q /content/drive/MyDrive/colab_training_bundle.zip -d /content/CapstoneUNet
!pip install -r /content/CapstoneUNet/requirements.txt
```

```bash
# Cell 3: Start the main training loop
%cd /content/CapstoneUNet
!python train.py --epochs 50 --batch-size 16 --device cuda
```
