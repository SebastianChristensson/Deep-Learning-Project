import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Transforms
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Download dataset
trainval_dataset = datasets.OxfordIIITPet(
    root='../data',
    split='trainval',
    target_types='binary-category',
    transform=transform,
    download=True
)

test_dataset = datasets.OxfordIIITPet(
    root='../data',
    split='test',
    target_types='binary-category',
    transform=transform,
    download=True
)

train_len = int(0.85 * len(trainval_dataset))
val_len = len(trainval_dataset) - train_len
train_dataset, val_dataset = random_split(trainval_dataset, [train_len, val_len])

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Load ResNet34
model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 1)  # binary classifier
model = model.to(device)

# Loss and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Train and eval functions
def train_epoch(model, loader):
    model.train()
    running_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.float().unsqueeze(1).to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
    return running_loss / len(loader.dataset)

def eval_epoch(model, loader):
    model.eval()
    loss_total = 0.0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.float().unsqueeze(1).to(device)
            out = model(x)
            loss = criterion(out, y)
            preds = torch.sigmoid(out).squeeze() > 0.5
            correct += (preds == y.squeeze()).sum().item()
            loss_total += loss.item() * x.size(0)
    return loss_total / len(loader.dataset), correct / len(loader.dataset)

# Logging
train_losses = []
val_losses = []
val_accuracies = []

# Training loop
epochs = 5
for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader)
    val_loss, val_acc = eval_epoch(model, val_loader)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

# Final test evaluation
test_loss, test_acc = eval_epoch(model, test_loader)
print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")

# # Save logs for plotting
# os.makedirs("logs", exist_ok=True)
# np.save("logs/train_losses.npy", np.array(train_losses))
# np.save("logs/val_losses.npy", np.array(val_losses))
# np.save("logs/val_accuracies.npy", np.array(val_accuracies))

# Save model
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/resnet34_dog_vs_cat.pth")

# Create logs directory if it doesn't exist
os.makedirs("logs", exist_ok=True)

# Create figure and axis
fig, ax1 = plt.subplots(figsize=(10, 5))

train_losses = [0.0796, 0.0116, 0.0093, 0.0022, 0.0025]
val_losses = [0.0194, 0.0160, 0.0188, 0.0142, 0.0089]
val_accuracies = [0.9909, 0.9946, 0.9946, 0.9964, 0.9946]

# Generate x-axis as 1-based epoch numbers
epochs_range = np.arange(1, len(train_losses) + 1)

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
ax2.plot(np.array(val_accuracies) * 100, label='Val Accuracy', color='tab:red', linewidth=2)
ax2.set_ylabel("Accuracy (%)", color='black')
ax2.tick_params(axis='y', labelcolor='black')

# Combine legends from both axes
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')

# Save and optionally show
fig.tight_layout()
plt.savefig("logs/training_plot.png")
plt.show()