# Core Python modules
import os
import argparse
import copy

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Vision-related
import torchvision.transforms as T
from torchvision import datasets
from torchvision.models import resnet34

# Visualization
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Misc
import numpy as np

# MLP head used for projection and prediction in BYOL
class MLPHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=4096, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)
# Load resnet34 backbone, removing final fully connected layer
def get_resnet34_backbone():
    resnet = resnet34(pretrained=False)
    backbone = nn.Sequential(*list(resnet.children())[:-1])
    return backbone, resnet.fc.in_features
# BYOL main model with online and target networks
class BYOL(nn.Module):
    def __init__(self, backbone, projection_dim=256, hidden_dim=4096, momentum=0.996):
        super().__init__()
        self.backbone, feat_dim = backbone

        self.online_proj = MLPHead(feat_dim, hidden_dim, projection_dim)
        self.online_pred = MLPHead(projection_dim, hidden_dim, projection_dim)

        self.target_backbone = copy.deepcopy(self.backbone)
        self.target_proj = copy.deepcopy(self.online_proj)

        self._deactivate_gradients()  # Freeze target network

        self.momentum = momentum

    def _deactivate_gradients(self):
        for p in list(self.target_backbone.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad = False

    @torch.no_grad()
    def update_moving_average(self):
        # EMA update of target network
        for o, t in zip(self.backbone.parameters(), self.target_backbone.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data
        for o, t in zip(self.online_proj.parameters(), self.target_proj.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data

    def forward(self, x1, x2):
        # Online network
        o1 = self.online_pred(self.online_proj(self.backbone(x1).squeeze()))
        o2 = self.online_pred(self.online_proj(self.backbone(x2).squeeze()))

        # Target network
        with torch.no_grad():
            t1 = self.target_proj(self.target_backbone(x1).squeeze())
            t2 = self.target_proj(self.target_backbone(x2).squeeze())

        return o1, o2, t1.detach(), t2.detach()
# BYOL loss function
def byol_loss(x, y):
    x = nn.functional.normalize(x, dim=-1)
    y = nn.functional.normalize(y, dim=-1)
    return 2 - 2 * (x * y).sum(dim=-1).mean()
# Load and optionally augment Oxford-IIIT Pet dataset
def get_pet_datasets(data_aug=False):
    normalize = T.Normalize(mean=[0.5]*3, std=[0.5]*3)
    base_transforms = [T.Resize((224, 224)), T.ToTensor(), normalize]

    if data_aug:
        train_transform = T.Compose([
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.4, 0.4, 0.4, 0.1),
            T.RandomGrayscale(p=0.2),
            *base_transforms
        ])
    else:
        train_transform = T.Compose(base_transforms)

    test_transform = T.Compose(base_transforms)

    dataset = datasets.OxfordIIITPet(root='.', download=True, target_types='category', transform=train_transform)
    train_len = int(0.8 * len(dataset))
    val_len = int(0.1 * len(dataset))
    test_len = len(dataset) - train_len - val_len

    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val_len, test_len])
    val_ds.dataset.transform = test_transform
    test_ds.dataset.transform = test_transform

    return train_ds, val_ds, test_ds
# Classifier head for fine-tuning
class FineTuneClassifier(nn.Module):
    def __init__(self, backbone, in_dim, num_classes):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x).squeeze()
        return self.classifier(x)
# Training loop for one epoch
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)
# Validation function
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = criterion(preds, y)
            total_loss += loss.item()
            correct += (preds.argmax(1) == y).sum().item()
            total += y.size(0)

    return total_loss / len(dataloader), 100. * correct / total
# Plot training and validation metrics
def plot_metrics(train_losses, val_losses, val_accuracies, filename="training_plot.png"):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(train_losses, label='Train Loss', color='tab:blue', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', color='tab:green', linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_title("Training and Validation Loss with Accuracy")

    ax2 = ax1.twinx()
    ax2.plot(np.array(val_accuracies), label='Val Accuracy', color='tab:red', linewidth=2)
    ax2.set_ylabel("Accuracy (%)", color='black')
    ax2.tick_params(axis='y', labelcolor='black')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    fig.tight_layout()
    os.makedirs("logs", exist_ok=True)
    plt.savefig(os.path.join("logs", filename))
    plt.close()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--byol_pretrain", action="store_true")
    parser.add_argument("--byol_epochs", type=int, default=10)
    parser.add_argument("--finetune_epochs", type=int, default=10)
    parser.add_argument("--use_data_aug", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64
    lr = 1e-3
    num_classes = 37

    # Load dataset
    train_ds, val_ds, test_ds = get_pet_datasets(data_aug=args.use_data_aug)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # BYOL Pretraining
    if args.byol_pretrain:
        print("🔁 Starting BYOL pretraining...")
        transform = train_ds.dataset.transform
        unlabeled_ds = datasets.OxfordIIITPet(root='.', download=True, target_types='category', transform=transform)
        unlabeled_loader = DataLoader(unlabeled_ds, batch_size=batch_size, shuffle=True)

        backbone = get_resnet34_backbone()
        byol = BYOL(backbone).to(device)
        optimizer = torch.optim.Adam(byol.parameters(), lr=lr)

        for epoch in range(args.byol_epochs):
            byol.train()
            total_loss = 0

            for img, _ in unlabeled_loader:
                x1 = transform(img)
                x2 = transform(img)
                x1, x2 = x1.to(device), x2.to(device)

                o1, o2, t1, t2 = byol(x1, x2)
                loss = byol_loss(o1, t2) + byol_loss(o2, t1)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                byol.update_moving_average()
                total_loss += loss.item()

            print(f"Epoch {epoch+1}/{args.byol_epochs} - BYOL Loss: {total_loss:.4f}")

        torch.save(byol.backbone.state_dict(), "byol_resnet34_backbone.pth")

    # Fine-tuning
    print("🎯 Fine-tuning on labeled data...")
    backbone, feat_dim = get_resnet34_backbone()

    if args.byol_pretrain:
        print("🔁 Loading BYOL pretrained weights.")
        backbone.load_state_dict(torch.load("byol_resnet34_backbone.pth"))

    model = FineTuneClassifier(backbone, feat_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_model = None
    best_val_loss = float('inf')
    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(args.finetune_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"\n✅ Test Accuracy: {test_acc:.2f}%")

    torch.save(model.state_dict(), "finetuned_resnet34_pet.pth")
    plot_metrics(train_losses, val_losses, val_accuracies, filename="resnet34_pet_training.png")

if __name__ == "__main__":
    main()
