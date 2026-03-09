import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.datasets import OxfordIIITPet
from torchvision import transforms
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from collections import defaultdict
import numpy as np
import random
import os
import copy

from training_utils import (
    get_datasets,
    get_model,
    unfreeze_next_sublayers,
    get_optimizer,
    train_one_epoch,
    validate
)

# ----- Configuration -----
# Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 64
lr = 1e-3
weight_decay = 1e-5
num_classes = 37
num_epochs = 32
os.makedirs("logs", exist_ok=True)


# Datasets
train_ds, val_ds, test_ds = get_datasets(data_aug=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

# Model
model = get_model(num_classes=num_classes, device=device)

# ----- Filter Cat Classes to 20% -----
# Identify cat and dog samples based on image filenames
cat_class_to_indices = defaultdict(list)
dog_indices = []
i=0
for idx in range(len(train_ds)):
    img_path, label = train_ds._images[idx], train_ds._labels[idx]
    filename = os.path.basename(img_path)
    if filename[0].isupper():  # Cat
        i+=1
        cat_class_to_indices[label].append(idx)
    else:  # Dog
        dog_indices.append(idx)

reduced_cat_indices = []
for breed, indices in cat_class_to_indices.items():
    keep_n = max(1, int(0.2 * len(indices)))
    reduced_cat_indices.extend(random.sample(indices, keep_n))

final_indices = reduced_cat_indices + dog_indices
filtered_dataset = Subset(train_ds, final_indices)

# ----- Compute Class Weights -----
subset_labels = [train_ds._labels[i] for i in final_indices]
class_weights = compute_class_weight('balanced', classes=np.unique(subset_labels), y=subset_labels)
class_weights = torch.tensor(class_weights, dtype=torch.float)

# ----- Create Weighted Sampler -----
class_counts = np.bincount(subset_labels)
sample_weights = [1.0 / class_counts[label] for label in subset_labels]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

#sampler = None
#class_weights = None

# ----- DataLoader -----
train_loader = DataLoader(filtered_dataset, batch_size=batch_size, sampler=sampler)

# ----- Loss and Optimizer -----
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = get_optimizer(model, lr, True, weight_decay)

# Training
train_losses, val_losses, val_accuracies = [], [], []
# Save best checkpoint
best_model = None
best_val_loss = 100.0

for epoch in range(1, num_epochs + 1):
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

    if epoch in [20]:
        lr*=0.1
        unfreeze_next_sublayers(model)
        optimizer = get_optimizer(model, lr, True, weight_decay)

# Final Test Evaluation on Best Model
model.load_state_dict(best_model)
test_loss, test_acc = validate(model, test_loader, criterion, device)
print(f"\nTest Accuracy: {test_acc:.2f}%")
# test_loss, test_acc = validate(model, test_loader, criterion, device)
# print(f"\nTest Accuracy: {test_acc:.2f}%")

def plot_metrics(train_losses, val_losses, val_accuracies):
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
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center right')

    fig.tight_layout()
    plt.savefig(f"logs/imbalanced_weighted_sampler")

# Plot
plot_metrics(train_losses, val_losses, val_accuracies)
