import matplotlib.pyplot as plt
import numpy as np
import random
import os

from .utils import get_mnist_dataset, get_paths

def explore_dataset():
    """Explore the MNIST dataset and visualize key aspects."""

    paths = get_paths()
    save_dir = paths['dataset_visualizations_dir']
    
    # Load dataset
    print("Loading MNIST dataset")
    train_dataset = get_mnist_dataset(train=True)
    test_dataset = get_mnist_dataset(train=False)
    
    # Shape and length
    print("\nDataset Information:")
    print(f"Train dataset length: {len(train_dataset)}")
    print(f"Test dataset length: {len(test_dataset)}")
    print(f"Image shape: {train_dataset[0][0].shape} (Channels x Height x Width)")
    
    # Head of dataset (first 5 labels)
    print("\nFirst 5 entries (index, label):")
    for i in range(5):
        _, label = train_dataset[i]
        print(f"Index {i}: Label {label}")
    
    # Plot first 5 images
    print("\nPlotting first 5 images")
    fig, axs = plt.subplots(1, 5, figsize=(15, 3))
    for i in range(5):
        img, label = train_dataset[i]
        img = img.squeeze().numpy()
        axs[i].imshow(img, cmap='gray')
        axs[i].set_title(f"Label: {label}")
        axs[i].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "first_5_images.png"))
    plt.show(block=True)  # Display and wait for user to close
    plt.close(fig)
    
    # Images with different masks
    print("\nGenerating and plotting images with different masks before training the agent")
    fig, axs = plt.subplots(2, 5, figsize=(15, 6))
    for i in range(5):
        img, label = train_dataset[random.randint(0, len(train_dataset)-1)]
        orig = img.squeeze().numpy()
        
        # Random mask size between 8x8 and 16x16
        h = random.randint(8, 16)
        w = random.randint(8, 16)
        sr = (28 - h) // 2
        sc = (28 - w) // 2
        masked = orig.copy()
        masked[sr:sr+h, sc:sc+w] = 0
        
        axs[0, i].imshow(orig, cmap='gray')
        axs[0, i].set_title(f"Original (Label: {label})")
        axs[0, i].axis('off')
        
        axs[1, i].imshow(masked, cmap='gray')
        axs[1, i].set_title(f"Masked {h}x{w}")
        axs[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "masked_images.png"))
    plt.show(block=True)  # Display and wait for user to close
    plt.close(fig)
    
    print(f"\nPlots are saved to {save_dir}")