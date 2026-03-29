import argparse
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
import monai
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism
from tqdm import tqdm
import time
import datetime
import matplotlib.pyplot as plt

from dataset import ProstateNpzDataset

def main():
    parser = argparse.ArgumentParser(description="Train U-Net on Prostate MRI")
    parser.add_argument("--train-dir", type=str, default="data/prostate_npz/prostate_npz_train", help="Path to training data")
    parser.add_argument("--val-dir", type=str, default="data/prostate_npz/prostate_npz_val", help="Path to validation data")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs to train")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"), help="Device to run on")
    parser.add_argument("--limit-samples", type=int, default=None, help="Limit number of dataset samples (for quick testing)")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory to save the best model")
    args = parser.parse_args()

    set_determinism(seed=42)

    # 1. Setup Datasets
    print("Loading datasets...")
    train_ds = ProstateNpzDataset(args.train_dir, augment=True) # Augments could be added here later
    val_ds = ProstateNpzDataset(args.val_dir, augment=False)

    if args.limit_samples:
        print(f"Limiting samples to {args.limit_samples} for quick testing.")
        train_ds = Subset(train_ds, range(min(args.limit_samples, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit_samples, len(val_ds))))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print(f"Train Dataset size: {len(train_ds)}")
    print(f"Val Dataset size:   {len(val_ds)}")
    print(f"Using device:       {args.device}")

    # 2. Setup Model
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=7,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(args.device)

    # 3. Setup Loss and Optimizer
    # DiceCELoss combines Dice Loss (good for class imbalance/boundaries) and Cross Entropy (good for stable pixel classification)
    loss_function = DiceCELoss(softmax=True, to_onehot_y=False) # Dataset already returns one-hot tensor (C, H, W)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # 4. Setup Evaluation Metric
    # reduction="mean_batch" calculates true macro mean for each class across the whole validation pass
    dice_metric = DiceMetric(include_background=False, reduction="mean_batch")

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    best_metric = -1
    best_metric_epoch = -1

    # Analytics Tracking
    epoch_loss_values = []
    metric_values = []
    class_names = ["Prostate1", "Prostate2", "Pubic Bone", "Bladder", "Rectum", "Seminal Vesicle"]
    metric_values_classes = {name: [] for name in class_names}

    print("\nStarting training...")
    start_time = time.time()
    
    # 5. Training Loop
    for epoch in range(args.epochs):
        print("-" * 10)
        print(f"Epoch {epoch + 1}/{args.epochs}")
        
        model.train()
        epoch_loss = 0
        step = 0
        
        # tqdm for progress bar over batches
        pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
        for batch_data in pbar:
            step += 1
            inputs, labels = batch_data["image"].to(args.device), batch_data["mask"].to(args.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            if step == 1 and epoch == 0:
                print(f"\nDEBUG: outputs shape = {outputs.shape}")
                print(f"DEBUG: labels shape = {labels.shape}")
            loss = loss_function(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        epoch_loss /= step
        epoch_loss_values.append(epoch_loss)
        print(f"Epoch {epoch + 1} Average Loss: {epoch_loss:.4f}")

        # 6. Validation Phase
        model.eval()
        with torch.no_grad():
            for val_data in tqdm(val_loader, desc=f"Validating Epoch {epoch + 1}"):
                val_inputs, val_labels = val_data["image"].to(args.device), val_data["mask"].to(args.device)
                
                val_outputs = model(val_inputs)
                val_outputs = torch.softmax(val_outputs, dim=1)
                val_preds = monai.networks.utils.one_hot(torch.argmax(val_outputs, dim=1, keepdim=True), num_classes=7)
                
                dice_metric(y_pred=val_preds, y=val_labels)
                
            # Aggregate the final Dice Score across all validation batches for the 6 actual classes
            metric_result_classes = dice_metric.aggregate()
            metric = metric_result_classes.mean().item()
            metric_values.append(metric)
            
            for i, name in enumerate(class_names):
                metric_values_classes[name].append(metric_result_classes[i].item())
                
            dice_metric.reset()
            
            print(f"Epoch {epoch + 1} Current Mean Dice (Macro): {metric:.4f}")
            for name in class_names:
                print(f"  - {name}: {metric_values_classes[name][-1]:.4f}")
            
            # Save the best model
            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                save_path = os.path.join(args.save_dir, "best_metric_model.pth")
                torch.save(model.state_dict(), save_path)
                print(f"*** New best metric! Saved model to {save_path} ***")

    end_time = time.time()
    print("\n" + "=" * 40)
    print(f"Training completed in {(end_time - start_time):.2f} seconds.")
    print(f"Best Metric: {best_metric:.4f} at Epoch: {best_metric_epoch}")
    print("=" * 40)

    # 7. Plotting Analytics
    print("Generating training metric graphs...")
    plt.figure("train", (12, 6))
    
    # Plot 1: Loss
    plt.subplot(1, 2, 1)
    plt.title("Epoch Average Loss")
    x_loss = [i + 1 for i in range(len(epoch_loss_values))]
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.plot(x_loss, epoch_loss_values, color="red")
    plt.grid(True)
    
    # Plot 2: Dice Score
    plt.subplot(1, 2, 2)
    plt.title("Val Mean Dice")
    x_metric = [i + 1 for i in range(len(metric_values))]
    plt.xlabel("Epoch")
    plt.ylabel("Dice Score")
    plt.plot(x_metric, metric_values, label="Mean (Macro)", linewidth=3, color="black")
    for name in class_names:
        plt.plot(x_metric, metric_values_classes[name], label=name, linestyle="--", alpha=0.7)
    plt.legend(loc="lower right", fontsize='small')
    plt.grid(True)
    
    plt.tight_layout()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create the nested visualizations directory
    output_dir = Path("visualizations/model_eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    graph_filename = output_dir / f"training_graphs_{timestamp}.png"
    plt.savefig(str(graph_filename))
    plt.close()
    print(f"Saved analytics graph to {graph_filename}")

if __name__ == "__main__":
    main()
