import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision import models
from torch.utils.data import random_split, Dataset
import random

class PartiallyLabeledDataset(Dataset):
    def __init__(self, base_dataset, labeled_fraction=1.0, seed=42):
        self.base_dataset = base_dataset
        self.labeled_fraction = labeled_fraction
        self.seed = seed
        self._set_labeled_indices()

    def _set_labeled_indices(self):
        random.seed(self.seed)
        indices = list(range(len(self.base_dataset)))
        labeled_count = int(len(indices) * self.labeled_fraction)
        self.labeled_indices = set(random.sample(indices, labeled_count))

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        if idx not in self.labeled_indices:
            y = -1  # Mark unlabeled samples
        return x, y

def get_datasets(data_aug=False, labeled_fraction=1.0):
    # Base normalization
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # Validation/Test transforms
    transform_base = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize
    ])

    # Training transform
    if data_aug:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            normalize
        ])
    else:
        train_transform = transform_base

    # Load train dataset
    train_dataset = datasets.OxfordIIITPet(
        root='../../data',
        split='trainval',
        target_types='category',
        transform=train_transform,
        download=True
    )

    # Apply partial labeling here
    train_dataset = PartiallyLabeledDataset(train_dataset, labeled_fraction=labeled_fraction)

    # Load test set
    test_dataset = datasets.OxfordIIITPet(
        root='../../data',
        split='test',
        target_types='category',
        transform=transform_base
    )

    # Split off validation
    test_len = int(0.9 * len(test_dataset))
    val_len = len(test_dataset) - test_len
    test_dataset, val_dataset = random_split(test_dataset, [test_len, val_len])

    return train_dataset, val_dataset, test_dataset


def get_model(num_classes, device):
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    model = model.to(device)

    # Freeze all
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze fc layer
    for param in model.fc.parameters():
        param.requires_grad = True

    return model

def unfreeze_next_sublayers(model, n=-1):
    """
    Gradually unfreezes the next `n` frozen sublayers of the ResNet model,
    starting from the deepest (e.g., layer4.2) to the shallowest (layer1.0).
    A sublayer includes all its internal components (convs, bns, downsample, etc).
    """
    if n==-1:
        for p in model.parameters():
            p.requires_grad = True
    else:
        layer_prefixes = ['layer4', 'layer3', 'layer2', 'layer1', 'bn1', 'conv1']
        named_modules = dict(model.named_modules())

        # Collect sublayer names, sorted from deepest to shallowest
        sublayer_names = []
        for prefix in layer_prefixes:
            sublayers = sorted(
                [name for name in named_modules
                if name.startswith(prefix + '.') and len(name.split('.')) == 2],
                reverse=True
            )
            sublayer_names.extend(sublayers)

        unfrozen = []
        for name in sublayer_names:
            module = named_modules[name]
            params = list(module.parameters())
            if any(not p.requires_grad for p in params):
                for p in params:
                    p.requires_grad = True
                unfrozen.append(name)
                if len(unfrozen) >= n:
                    break

        if unfrozen:
            print(f"Unfroze sublayers: {', '.join(unfrozen)}")
        else:
            print("All sublayers are already unfrozen.")


def set_batchnorm_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

def freeze_batchnorm(model):
    for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                for param in m.parameters():
                    param.requires_grad = False  # Freeze the gradients

def get_optimizer(model, base_lr, layerwise_lr=False, weight_decay=0.0):
    if not layerwise_lr:
        return torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=base_lr, weight_decay=weight_decay)

    # Layer-wise LR: lower LR for earlier layers, higher for last layers
    param_groups = []
    lr = base_lr
    wd = weight_decay
    layers = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
    for layer_name in reversed(layers):
        layer = getattr(model, layer_name)
        params = list(layer.parameters())
        trainable_params = [p for p in params if p.requires_grad]
        if trainable_params:
            param_groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "weight_decay": wd
                }
            )
            print(f"[Adam] Added: {layer_name} → lr = {lr:.9f}, l2 = {wd:.6f}")
            lr = lr / 3.0
            wd = wd * 2.0

    return torch.optim.Adam(param_groups, lr=1e-8)

def add_new_param_groups(optimizer, model, base_lr, layerwise_lr=False, weight_decay=0.0):
    existing_param_ids = {id(p) for group in optimizer.param_groups for p in group['params']}

    if not layerwise_lr:
        # Simple fallback: all remaining new params get same LR
        new_params = [p for p in model.parameters() if p.requires_grad and id(p) not in existing_param_ids]
        if new_params:
            optimizer.add_param_group({
                'params': new_params,
                'lr': base_lr,
                'weight_decay': weight_decay
            })
        
    else:
        # Add sublayers with layerwise LR
        layer_prefixes = ['layer4', 'layer3', 'layer2', 'layer1', 'bn1', 'conv1']
        named_modules = dict(model.named_modules())

        sublayer_names = []
        for prefix in layer_prefixes:
            sublayers = sorted(
                [name for name in named_modules
                 if name.startswith(prefix + '.') and len(name.split('.')) == 2],
                reverse=True
            )
            sublayer_names.extend(sublayers)

        for i, name in enumerate(sublayer_names):
            module = named_modules[name]
            params = [p for p in module.parameters() if p.requires_grad and id(p) not in existing_param_ids]
            if params:
                lr = base_lr * (0.5 ** (i + 1))
                wd = weight_decay * (1.5 ** (i + 1)) 
                optimizer.add_param_group({
                    'params': params,
                    'lr': lr,
                    'weight_decay': wd
                })
                print(f"[Adam] Added: {name} → lr = {lr:.9f}, l2 = {wd:.6f}")

def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    running_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
    return running_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)
