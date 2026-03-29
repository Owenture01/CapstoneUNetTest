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
    parser.add_argument("--weights", type=str, default=None, help="Path to .pth weights file to load before evaluation")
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
    # 1 input channel (MRI), 7 output channels (Background + 6 Labels)
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=7,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(args.device)

    # Load weights if provided
    if args.weights:
        print(f"Loading trained weights from {args.weights}...")
        model.load_state_dict(torch.load(args.weights, map_location=args.device))
        
    model.eval()

    # MONAI Metric for computing Dice Overlap
    # reduction="mean_batch" calculates the mean for each class across the entire batch
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")

    print("\nStarting evaluation pass...")
    
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Evaluating"):
            val_inputs = batch_data["image"].to(args.device)
            val_labels = batch_data["mask"].to(args.device)

            # Get raw logits from the model
            val_outputs = model(val_inputs)
            
            # Since output is 7 channels (logits), we apply Softmax to get probabilities [0, 1] across classes
            val_outputs = torch.softmax(val_outputs, dim=1)
            
            # Convert probabilities to one-hot predictions by taking the argmax
            val_preds = monai.networks.utils.one_hot(torch.argmax(val_outputs, dim=1, keepdim=True), num_classes=7)

            # The Metric expects shape (B, C, H, W) where C is class channels
            dice_metric(y_pred=val_preds, y=val_labels)

    # Aggregate returns a tensor of shape (C,) representing the mean dice for each class
    metric_result_classes = dice_metric.aggregate() # Shape: (6,) because include_background=False
    metric_result_macro = metric_result_classes.mean().item()
    
    # Store individual class scores
    class_names = ["Prostate1", "Prostate2", "Pubic Bone", "Bladder", "Rectum", "Seminal Vesicle"]
    class_scores = {name: metric_result_classes[i].item() for i, name in enumerate(class_names)}
    
    # Reset the metric for future use (standard practice)
    dice_metric.reset()

    print(f"\n======================================")
    print(f"Evaluation Complete (Model Version: {args.model_version})")
    print(f"Mean Dice/F1 Score (Macro): {metric_result_macro:.4f}")
    for name, score in class_scores.items():
        print(f"  - {name}: {score:.4f}")
    if args.model_version == "baseline_untrained":
        print(f"Note: An untrained network will likely score very near 0 on all items.")
    print(f"======================================")

    import datetime
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Log to CSV
    log_file = Path(args.log_file)
    file_exists = log_file.exists()
    
    with open(log_file, "a") as f:
        # Write header if new file
        if not file_exists:
            headers = ["Timestamp", "Model_Version", "Mean_Dice_Macro"] + [f"{name}_Dice" for name in class_names] + ["Notes"]
            f.write(",".join(headers) + "\n")
        
        notes = "Randomly initialized baseline" if args.model_version == "baseline_untrained" else ""
        
        # Format the row values
        row_values = [current_time, args.model_version, f"{metric_result_macro:.4f}"]
        row_values.extend([f"{score:.4f}" for score in class_scores.values()])
        row_values.append(notes)
        
        f.write(",".join(row_values) + "\n")
    
    print(f"Appended results to {log_file}")

if __name__ == "__main__":
    main()
