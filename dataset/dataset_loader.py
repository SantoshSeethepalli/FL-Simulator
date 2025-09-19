import sys
sys.dont_write_bytecode = True
import os
import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from medmnist import INFO
from medmnist.dataset import PathMNIST
from torchvision import transforms

DATA_FLAG = 'pathmnist'
info = INFO[DATA_FLAG]
n_channels = info['n_channels']
n_classes = len(info['label'])

# Simple transforms
train_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*n_channels, std=[0.5]*n_channels)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*n_channels, std=[0.5]*n_channels)
])

class MedMNISTWrapper(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __getitem__(self, index):
        img, target = self.dataset[index]
        target = target.squeeze()
        return img, target
    
    def __len__(self):
        return len(self.dataset)

def load_dataset(isTrainDataset=True):
    """Load PathMNIST dataset"""
    split = 'train' if isTrainDataset else 'test'
    transform = train_transform if isTrainDataset else test_transform
    
    data_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    medmnist_dataset = PathMNIST(
        root=data_dir,
        split=split,
        transform=transform,
        download=True
    )
    
    return MedMNISTWrapper(medmnist_dataset)

def split_client_datasets(dataset, clientNum, roundNum):
    """Simple data distribution for clients"""
    total_samples = len(dataset)
    samples_per_client_round = total_samples // (clientNum * roundNum)
    
    clientDatasets = [[] for _ in range(clientNum)]
    
    # Simple sequential distribution
    start_idx = 0
    for round_num in range(roundNum):
        for client in range(clientNum):
            end_idx = start_idx + samples_per_client_round
            if end_idx > total_samples:
                end_idx = total_samples
                
            indices = list(range(start_idx, end_idx))
            np.random.shuffle(indices)  # Add some randomness
            
            clientDatasets[client].append(Subset(dataset, indices))
            start_idx = end_idx
            
            if start_idx >= total_samples:
                start_idx = 0  # Wrap around if needed
    
    return clientDatasets

def get_dataloader(dataset, batch_size=32, shuffle=True):
    """Simple dataloader creation"""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)