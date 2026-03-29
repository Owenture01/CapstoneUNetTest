import argparse
import random
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from monai.networks.nets import UNet
from monai.losses.dice import DiceCELoss
from monai.metrics import DiceMetric
import monai.transforms as transforms
import monai.networks.utils
from monai.transforms import AsDiscrete

from dataset import ProstateNpzDataset

def main():
    parser = argparse.ArgumentParser(description="Live Prediction with U-Net")
    parser.add_argument("--image", type=str, default=None, help="Path to a specific .npz file for prediction")
    parser.add_argument("--data-dir", type=str, default="data/prostate_npz/prostate_npz_val", help="Dataset directory to pull random image from if no --image is provided")
    parser.add_argument("--weights", type=str, default="checkpoints/best_metric_model.pth", help="Path to the trained model weights")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()

    # 1. Initialize identical Model Architecture (7 output channels)
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=7,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(args.device)

    # Load Weights
    print(f"Loading weights from {args.weights}...")
    try:
        model.load_state_dict(torch.load(args.weights, map_location=args.device))
    except FileNotFoundError:
        print(f"Error: Could not find {args.weights}. Have you trained the model yet?")
        return
    model.eval()

    # 2. Determine which file to process (Specific vs Random)
    if args.image and os.path.exists(args.image):
        file_path = args.image
        print(f"\nLoading specific image: {file_path}")
        
        # Load and transform manually to simulate live ingestion
        data = np.load(file_path)
        image = np.expand_dims(data['image'], axis=0) # Add channel dim
        mask = np.expand_dims(data['mask'], axis=0)
        
        img_xfm = transforms.Compose([transforms.Resize((256, 256)), transforms.EnsureType(dtype=torch.float32)])
        mask_xfm = transforms.Compose([transforms.Resize((256, 256), mode="nearest"), transforms.EnsureType(dtype=torch.int64)])
        oh_xfm = AsDiscrete(to_onehot=7)
        
        # Add batch dimension (B=1)
        image_tensor = img_xfm(image).unsqueeze(0).to(args.device)
        mask_tensor = oh_xfm(mask_xfm(mask)).unsqueeze(0).to(args.device)
    else:
        if args.image:
            print(f"Warning: {args.image} not found. Falling back to random validation slice.")
            
        print(f"\nLoading a random validation slice from {args.data_dir}...")
        dataset = ProstateNpzDataset(args.data_dir)
        idx = random.randint(0, len(dataset) - 1)
        sample = dataset[idx]
        file_path = sample['path']
        print(f"Selected: {file_path}")
        
        # Add batch dimension (B=1)
        image_tensor = sample['image'].unsqueeze(0).to(args.device)
        mask_tensor = sample['mask'].unsqueeze(0).to(args.device)

    # 3. Setup analytics parsers
    loss_function = DiceCELoss(softmax=True, to_onehot_y=False)
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
    class_names = ["Prostate1", "Prostate2", "Pubic Bone", "Bladder", "Rectum", "Seminal Vesicle"]

    # 4. Perform live Prediction
    with torch.no_grad():
        raw_outputs = model(image_tensor)
        
        # Calculate Average Loss
        loss = loss_function(raw_outputs, mask_tensor)
        print(f"\n-> Average Prediction Loss: {loss.item():.4f}")
        
        # Calculate Dice per class
        probabilities = torch.softmax(raw_outputs, dim=1)
        # Convert prediction back to one-hot structure for the MONAI metric tool
        preds_one_hot = monai.networks.utils.one_hot(torch.argmax(probabilities, dim=1, keepdim=True), num_classes=7)
        dice_metric(y_pred=preds_one_hot, y=mask_tensor)
        
        dice_scores = dice_metric.aggregate()
        print("\n-> Dice Scores Breakdown:")
        for i, name in enumerate(class_names):
            print(f"   - {name}: {dice_scores[i].item():.4f}")

        # 5. Extract flat 2D arrays for Visualization
        true_mask_np = torch.argmax(mask_tensor.squeeze(0), dim=0).cpu().numpy()
        pred_mask_np = torch.argmax(probabilities.squeeze(0), dim=0).cpu().numpy()
        image_np = image_tensor.squeeze().cpu().numpy()

        # 6. Build the Visual Legend Plot
        # Tab10 gives us 10 distinct, identifiable colors
        cmap = plt.get_cmap("tab10")
        
        # We clamp the normalizer from 0 to 9 so the colors stay exactly assigned to classes 0-6
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(image_np, cmap="gray")
        axes[0].set_title("Original MRI", fontsize=14)
        axes[0].axis("off")

        # Overlay masks with interpolation='nearest' to show crisp pixel edges, not blurry gradients
        axes[1].imshow(true_mask_np, cmap=cmap, vmin=0, vmax=9, interpolation="nearest")
        axes[1].set_title("Ground Truth", fontsize=14)
        axes[1].axis("off")

        axes[2].imshow(pred_mask_np, cmap=cmap, vmin=0, vmax=9, interpolation="nearest")
        axes[2].set_title("Model Prediction", fontsize=14)
        axes[2].axis("off")

        # Build legend patches
        legend_labels = ["Background"] + class_names
        # We index the colormap from 0 to 6 with respect to the 0-9 clamp range
        colors = [cmap(i/9) for i in range(7)] 
        patches = [mpatches.Patch(color=colors[i], label=legend_labels[i]) for i in range(7)]
        
        # Place legend below the images
        fig.legend(handles=patches, loc="lower center", ncol=7, fontsize=12, bbox_to_anchor=(0.5, 0.05))
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.2) # Make room for legend at the bottom
        
        # Save output
        out_dir = Path("visualizations/live_evaluations")
        out_dir.mkdir(parents=True, exist_ok=True)
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = out_dir / f"live_prediction_{ts}.png"
        
        plt.savefig(save_path, bbox_inches="tight")
        print(f"\nSuccessfully generated layout! Saved to: {save_path}")

if __name__ == "__main__":
    main()
