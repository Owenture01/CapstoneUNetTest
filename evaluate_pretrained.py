import argparse
import torch
import monai
from monai.networks.nets import UNet
from monai.metrics import DiceMetric
from monai.utils import set_determinism
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
from pathlib import Path

from dataset import ProstateNpzDataset

def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Evaluation of U-Net on Prostate MRI")
    parser.add_argument("--data-dir", type=str, default="data/prostate_npz/prostate_npz_val", help="Path to evaluation data")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for evaluation")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"), help="Device to run on")
    parser.add_argument("--model-version", type=str, default="baseline_untrained", help="Identifier for this specific model/run")
    parser.add_argument("--log-file", type=str, default="benchmark_results.csv", help="CSV file to append results to")
    args = parser.parse_args()

    set_determinism(seed=42)

    print(f"Loading data from {args.data_dir}...")
    try:
        val_ds = ProstateNpzDataset(args.data_dir)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Dataset size: {len(val_ds)}")
    print(f"Using device: {args.device}")

    # Define a standard UNet architecture from MONAI
    # 1 input channel (MRI), 1 output channel (Mask)
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(args.device)

    # In a true zero-shot without a specialized model hub, we evaluate the randomly initialized topology,
    # OR we would load weights here if we had downloaded specific prostate segmentation weights.
    # For this baseline, we use the untrained weights from instantiation to see the "random guess" floor.
    model.eval()

    # MONAI Metric for computing Dice Overlap
    # include_background=True because we only have 1 class channel (foreground) mapped as binary 1/0
    dice_metric = DiceMetric(include_background=True, reduction="mean")

    print("\nStarting evaluation pass...")
    
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Evaluating"):
            val_inputs = batch_data["image"].to(args.device)
            val_labels = batch_data["mask"].to(args.device)

            # Get raw logits from the model
            val_outputs = model(val_inputs)
            
            # Since output is 1 channel (logits), we apply Sigmoid to get probabilities [0, 1]
            val_outputs = torch.sigmoid(val_outputs)
            
            # Threshold probabilities to binary mask (0 or 1) using 0.5 threshold
            val_outputs = (val_outputs > 0.5).float()

            # The Metric expects shape (B, C, H, W) where C is class channels
            dice_metric(y_pred=val_outputs, y=val_labels)

    # Aggregate the final Dice Score across all batches
    metric_result = dice_metric.aggregate().item()
    
    # Reset the metric for future use (standard practice)
    dice_metric.reset()

    print(f"\n======================================")
    print(f"Evaluation Complete (Model Version: {args.model_version})")
    print(f"Mean Dice Score: {metric_result:.4f}")
    if args.model_version == "baseline_untrained":
        print(f"Note: A Dice score of 0.0 means 0% overlap. An untrained network will likely score very near 0.")
    print(f"======================================")

    # Log to CSV
    log_file = Path(args.log_file)
    file_exists = log_file.exists()
    
    with open(log_file, "a") as f:
        if not file_exists:
            f.write("Model_Version,Dice_Score,Notes\n")
        
        notes = "Randomly initialized baseline" if args.model_version == "baseline_untrained" else ""
        f.write(f"{args.model_version},{metric_result:.4f},{notes}\n")
    
    print(f"Appended results to {log_file}")

if __name__ == "__main__":
    main()
