import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, OneCycleLR
from torchvision import models
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import copy
import torchlars


'''Structure:
1. Devide training data into labeled and unlabeled
2. Setup BYOL pipline with resnet, projection, prediction
3. Pretraining with BYOL:
    - Feed two different RandomResizedCrop of the same image through the online and target networks
    - Calcualte loss and gradients and use it to update encoder, projector, and predictor in the online network
    - Update the target networks encoder and projector using exponential moving average of online network
4. Do supervised fintuning using gradient decent
'''


from training_utils import (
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


class MLPHead(nn.Module): 
    '''Structure for projection and prediction networks'''
    def __init__(self, in_dim, hidden_dim=4096, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)
    

class BYOL(nn.Module):
    def __init__(self, base_encoder, projection_dim=256, hidden_dim=4096):
        super().__init__()

        # Online encoder
        self.online_encoder = base_encoder
        self.online_projector = MLPHead(in_dim=512, hidden_dim=hidden_dim, out_dim=projection_dim)
        self.online_predictor = MLPHead(in_dim=projection_dim, hidden_dim=hidden_dim, out_dim=projection_dim)

        # Target encoder (EMA copy of online encoder)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.projector)
        
        # Dont update paramters in target network during backpropagation
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    def forward(self, x1, x2):
        # Online network
        o1 = self.predictor(self.projector(self.encoder(x1)))
        o2 = self.predictor(self.projector(self.encoder(x2)))

        # Target network (no grad)
        with torch.no_grad():
            t1 = self.target_projector(self.target_encoder(x1))
            t2 = self.target_projector(self.target_encoder(x2))

        return o1, o2, t1.detach(), t2.detach()

    @torch.no_grad()
    def update_target_network(self, momentum=0.996):
        for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            param_k.data = momentum * param_k.data + (1. - momentum) * param_q.data
        for param_q, param_k in zip(self.projector.parameters(), self.target_projector.parameters()):
            param_k.data = momentum * param_k.data + (1. - momentum) * param_q.data

def byol_loss(p, z):
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return 2 - 2 * (p * z).sum(dim=1).mean()

def main():
    # Device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Run on gpu if possbile

    # Get data:
    batch_size = 64
    train_ds, val_ds, test_ds = get_datasets(data_aug= False) # No offline data augmentation
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Get model:
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

    # Get optimizer:    
    

    # BTOL pretraining
    bla = 4

if __name__ == "__main__":
    main()