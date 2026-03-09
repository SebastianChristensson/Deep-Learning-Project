import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, OneCycleLR
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import copy
import json

from Projekt.E_Project.Semi_supervised.BYOL_test.training_utils import (
    PartiallyLabeledDataset,
    get_datasets,
    get_model,
    unfreeze_next_sublayers,
    get_optimizer,
    add_new_param_groups,
    set_batchnorm_eval,
    freeze_batchnorm,
    train_one_epoch,
    validate
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["simultaneous", "gradual"], default="gradual")
    parser.add_argument("--num_epochs", type=int, default=25)
    parser.add_argument("--l", type=int, default=-1)
    parser.add_argument("--use_data_aug", type=bool, default=False)
    parser.add_argument("--l2_reg", type=bool, default=False)
    parser.add_argument("--freeze_bn", type=bool, default=False)
    parser.add_argument("--eval_bn", type=bool, default=False)
    parser.add_argument("--layerwise_lr", type=bool, default=False)
    parser.add_argument("--use_byol", type=bool, default=True)
    args = parser.parse_args()

    # Config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64
    lr = 1e-3
    if args.l2_reg:
        if args.use_data_aug:
            weight_decay = 1e-5
        else:
            weight_decay = 5e-5
    else:
        weight_decay = 0
    num_classes = 37
    os.makedirs("logs", exist_ok=True)

    # Data
    train_ds, val_ds, test_ds = get_datasets(data_aug=args.use_data_aug, labeled_fraction=1.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Model
    model = get_model(num_classes=num_classes, device=device)

    # Optional: Load BYOL-pretrained backbone
    pretrained_path = "models/byol_resnet34_backbone.pth"
    if args.use_byol and os.path.exists(pretrained_path):
        print("🧠 Loading BYOL pretrained weights...")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    else:
        print("⚠️ BYOL not used or weights not found — training from scratch.")


   # if args.strategy == "simultaneous":
    #     unfreeze_next_sublayers(model, args.l)
    # elif args.strategy == "gradual":
    #     unfreeze_next_sublayers(model)

    if args.freeze_bn:
        freeze_batchnorm(model)
    if args.eval_bn:
        set_batchnorm_eval(model)

    optimizer = get_optimizer(model, lr, args.layerwise_lr, weight_decay)
    # Scheduler: OneCycleLR based on total number of steps
   # scheduler = OneCycleLR(
    #    optimizer,
    #    max_lr=lr,
    #    steps_per_epoch=len(train_loader),
    #    epochs=16,
    #    pct_start=0.3,
    #    anneal_strategy='cos',
    #    cycle_momentum=False,
   # )
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    # Training
    train_losses, val_losses, val_accuracies = [], [], []
    # Save best checkpoint
    best_model = None
    best_val_loss = 100

    for epoch in range(1, args.num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # Save best model
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:2d}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")

        if args.strategy == "gradual" and epoch in[20,22,24,26,28]:
            lr = 0.1*lr if epoch == 20 else lr
            if epoch == 20 or epoch == 26:
                unfreeze_next_sublayers(model,3)
            elif epoch == 22:
                unfreeze_next_sublayers(model,6)
            elif epoch == 24:
                unfreeze_next_sublayers(model,4)
            else:
                unfreeze_next_sublayers(model,-1)
            if args.freeze_bn:
                freeze_batchnorm(model)
            if args.eval_bn:
                set_batchnorm_eval(model)
           # add_new_param_groups(optimizer, model, lr, args.layerwise_lr, weight_decay)
            # scheduler = StepLR(optimizer, scheduler.get_last_lr()[0])
            optimizer = get_optimizer(model, lr, args.layerwise_lr, weight_decay)
        if args.strategy == "simultaneous" and epoch in [20]:
            lr*=0.1
            unfreeze_next_sublayers(model, args.l)
            if args.freeze_bn:
                freeze_batchnorm(model)
            if args.eval_bn:
                set_batchnorm_eval(model)
            optimizer = get_optimizer(model, lr, args.layerwise_lr, weight_decay)
            # add_new_param_groups(optimizer, model, lr, args.layerwise_lr, weight_decay)
           # scheduler = OneCycleLR(
           #     optimizer,
           #     max_lr=[group['lr'] for group in optimizer.param_groups],
           #     steps_per_epoch=len(train_loader),
           #     epochs=args.num_epochs-16,
           #     cycle_momentum=False,
           # )

    # Plot
    plot_metrics(train_losses, val_losses, val_accuracies, args)

    # Final Test Evaluation on Best Model
    model.load_state_dict(best_model)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    # test_loss, test_acc = validate(model, test_loader, criterion, device)
    # print(f"\nTest Accuracy: {test_acc:.2f}%")

    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/resnet34_breeds.pth")

    # Save metrics
    metrics_path = f"logs/metrics_{'byol' if args.use_byol else 'scratch'}.json"
    metrics = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "args": vars(args)  # Save all args for consistent naming later
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f)

    return test_acc


def plot_metrics(train_losses, val_losses, val_accuracies, args):
    # Create figure and axis
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Plot training and validation loss on primary y-axis
    ax1.plot(train_losses, label='Train Loss', color='tab:blue', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', color='tab:green', linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_title("Training and Validation Loss with Validation Accuracy per Epoch")

    # Ensure x-axis shows integer epochs
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Create secondary y-axis for accuracy
    ax2 = ax1.twinx()
    ax2.plot(np.array(val_accuracies), label='Val Accuracy', color='tab:red', linewidth=2)
    ax2.set_ylabel("Accuracy (%)", color='black')
    ax2.tick_params(axis='y', labelcolor='black')

    # Combine legends from both axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')

    fig.tight_layout()
    plt.savefig(f"logs/strategy-{args.strategy}_data_aug-{args.use_data_aug}_l2reg-{args.l2_reg}_freezeBN-{args.freeze_bn}_lwlr-{args.layerwise_lr}_l-{args.l}.png")

if __name__ == "__main__":
    main()
