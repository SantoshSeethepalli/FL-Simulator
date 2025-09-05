import matplotlib.pyplot as plt

def show_sample_images(num_images=16, isTrainDataset=True):
    """Display a grid of sample images from the dataset."""
    dataset = load_dataset(isTrainDataset)
    loader = get_dataloader(dataset, batchSize=num_images)
    images, labels = next(iter(loader))
    images = images[:num_images]
    labels = labels[:num_images]
    # Unnormalize for display
    images = images * 0.5 + 0.5
    n_rows = int(num_images ** 0.5)
    n_cols = int(num_images / n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*2, n_rows*2))
    for i, ax in enumerate(axes.flat):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        ax.imshow(img)
        ax.set_title(f"Label: {labels[i].item()}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()
import sys
sys.dont_write_bytecode = True
import os

import torch
from torch.utils.data import DataLoader, Dataset, Subset
import medmnist
from medmnist import INFO
from medmnist.dataset import PathMNIST

from torchvision import transforms

DATA_FLAG = 'pathmnist'   # available medNIST dataset type = 'pathmnist' | 'chestmnist' | 'dermamnist' etc
info = INFO[DATA_FLAG]
n_channels = info['n_channels']
n_classes = len(info['label'])

# Transformation
data_transform = transforms.Compose([
    transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5]*n_channels, std=[.5]*n_channels)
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

def load_dataset(isTrainDataset=True) -> Dataset:
    split = 'train' if isTrainDataset else 'test'
    

    data_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    medmnistDataset = PathMNIST(
        root=data_dir,
        split=split,
        transform=data_transform,
        download=True
    )

    return MedMNISTWrapper(medmnistDataset)

def split_client_datasets(dataset, clientNum, roundNum):
    ""
    countPerSet = len(dataset) // (clientNum * roundNum)
    clientDatasets = [[] for _ in range(clientNum)]
    for client in range(clientNum):
        for round in range(roundNum):
            low = countPerSet * (round + client * roundNum)
            high = low + countPerSet
            subsetIndices = [i for i in range(low, high)]
            clientDatasets[client].append(Subset(dataset, subsetIndices))
    return clientDatasets

def get_dataloader(dataset, batchSize=64):
    dataloader = DataLoader(
        dataset=dataset, batch_size=batchSize, shuffle=True, drop_last=True
    )
    return dataloader