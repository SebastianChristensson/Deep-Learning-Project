# byol_pretrain.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import OxfordIIITPet
from torchvision.models import resnet34
import copy
import os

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

class BYOL(nn.Module):
    def __init__(self, backbone, projection_dim=256, hidden_dim=4096, momentum=0.996):
        super().__init__()
        self.backbone, feat_dim = backbone
        self.online_proj = MLPHead(feat_dim, hidden_dim, projection_dim)
        self.online_pred = MLPHead(projection_dim, hidden_dim, projection_dim)
        self.target_backbone = copy.deepcopy(self.backbone)
        self.target_proj = copy.deepcopy(self.online_proj)
        self._deactivate_gradients()
        self.momentum = momentum

    def _deactivate_gradients(self):
        for p in list(self.target_backbone.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad = False

    @torch.no_grad()
    def update_moving_average(self):
        for o, t in zip(self.backbone.parameters(), self.target_backbone.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data
        for o, t in zip(self.online_proj.parameters(), self.target_proj.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data

    def forward(self, x1, x2):
        o1 = self.online_pred(self.online_proj(self.backbone(x1).squeeze()))
        o2 = self.online_pred(self.online_proj(self.backbone(x2).squeeze()))
        with torch.no_grad():
            t1 = self.target_proj(self.target_backbone(x1).squeeze())
            t2 = self.target_proj(self.target_backbone(x2).squeeze())
        return o1, o2, t1, t2

def byol_loss(x, y):
    x = nn.functional.normalize(x, dim=-1)
    y = nn.functional.normalize(y, dim=-1)
    return 2 - 2 * (x * y).sum(dim=-1).mean()

def get_backbone():
    model = resnet34(weights=None)
    backbone = nn.Sequential(*list(model.children())[:-1])
    return backbone, model.fc.in_features

def main(epochs=10, batch_size=64, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    dataset = OxfordIIITPet(root='../../data', download=True, target_types='category', transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    backbone = get_backbone()
    model = BYOL(backbone).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for x, _ in loader:
            x1 = torch.stack([transform(img) for img in x])
            x2 = torch.stack([transform(img) for img in x])
            x1, x2 = x1.to(device), x2.to(device)
            o1, o2, t1, t2 = model(x1, x2)
            loss = byol_loss(o1, t2) + byol_loss(o2, t1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.update_moving_average()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} - BYOL Loss: {total_loss:.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.backbone.state_dict(), "models/byol_resnet34_backbone.pth")
    print("✅ Saved BYOL pretrained backbone.")

if __name__ == "__main__":
    main()
