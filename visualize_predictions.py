import argparse
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from monai.networks.nets import UNet
from dataset import ProstateNpzDataset
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Visualize U-Net Predictions")
    parser.add_argument("--data-dir", type=str, default="data/prostate_npz/prostate_npz_val", help="Path to evaluation data")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of random slices to visualize")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"), help="Device to run on")
    parser.add_argument("--out-dir", type=str, default="visualizations", help="Output directory for saved images")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pth checkpoint to use trained weights")
    args = parser.parse_args()

    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {args.data_dir}...")
    dataset = ProstateNpzDataset(args.data_dir)
    print(f"Dataset size: {len(dataset)}")

    # Define model architecture (must match what was evaluated)
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=7,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(args.device)

    if args.weights:
        print(f"Loading weights from {args.weights}...")
        model.load_state_dict(torch.load(args.weights, map_location=args.device))
        
    model.eval()

    # Pick random indices
    indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))

    print(f"\nGenerating visualizations for {len(indices)} samples...")

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = dataset[idx]
            file_path = sample["path"]
            
            # Prepare tensors for model (add batch dimension B=1)
            image_tensor = sample["image"].unsqueeze(0).to(args.device) # (1, 1, H, W)
            # True mask is (7, H, W) one-hot. Convert to (H, W) label map for plotting
            true_mask = torch.argmax(sample["mask"], dim=0).numpy()

            # Run inference
            pred_logits = model(image_tensor)
            pred_probs = torch.softmax(pred_logits, dim=1)
            # Argmax across the 7 class channels, squeeze the batch dimension
            pred_mask = torch.argmax(pred_probs, dim=1).squeeze(0).cpu().numpy() # (H, W)

            # Move image back to CPU for plotting
            image_np = image_tensor.squeeze().cpu().numpy() # (H, W)

            # Plotting
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(image_np, cmap="gray")
            axes[0].set_title(f"Original MRI\n{Path(file_path).name}")
            axes[0].axis("off")

            axes[1].imshow(true_mask, cmap="gray")
            axes[1].set_title("Ground Truth Mask")
            axes[1].axis("off")

            axes[2].imshow(pred_mask, cmap="gray")
            axes[2].set_title(f"{'Trained' if args.weights else 'Untrained'} U-Net Prediction")
            axes[2].axis("off")

            save_path = out_dir / f"eval_sample_{i}.png"
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            
            print(f"Saved: {save_path}")

    print("\nVisualization complete.")

if __name__ == "__main__":
    main()
