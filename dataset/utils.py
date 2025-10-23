import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os

def get_mnist_dataloader(batch_size=32, train=True, shuffle=None):
    """
    Get MNIST DataLoader with appropriate transformations.
    """
    if shuffle is None:
        shuffle = train
    
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    dataset = datasets.MNIST(
        root='./data', 
        train=train, 
        download=True, 
        transform=transform
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle
    )
    
    return dataloader

def get_paths():
    """Get directory paths for saving models and results."""
    paths = {
        'save_dir': 'models',
        'metrics_dir': 'models/metrics',
        'dataset_visualizations_dir': 'models/dataset_visualizations',
        'train_visualizations_dir': 'models/train_visualizations', 
        'test_visualizations_dir': 'models/test_visualizations',
        'ae_path': 'models/autoencoder_final.pth',
        'dqn_joint_path': 'models/dqn_agent_joint_final.pth',
        'dqn_traditional_path': 'models/dqn_agent_traditional_final.pth',
        'discriminator_path': 'models/discriminator_final.pth'
    }
    
    # Create directories
    for path in paths.values():
        if path.endswith('.pth'):
            continue
        os.makedirs(path, exist_ok=True)
    
    return paths

if __name__ == "__main__":
    # Test the dataloader
    loader = get_mnist_dataloader(batch_size=5, train=True)
    images, labels = next(iter(loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels}")

