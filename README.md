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

## Visualizing the Output

To see the original MRI next to the Ground Truth Mask and the Model's prediction, run the visualization script:

```bash
python visualize_predictions.py
```

This will select 3 random slices from the validation set and save the graphic comparisons to the `visualizations/` folder.
