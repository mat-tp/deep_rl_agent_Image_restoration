# test_autoencoder.py
# Evaluate trained AutoEncoder on MNIST datasets (clean, standard, combined)

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from lpips import LPIPS

# Local imports
from networks.autoencoder import AutoEncoder

# -------------------------------
# Device and paths
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# Custom MNIST CSV loader
# -------------------------------
class MNISTFromCSV(Dataset):
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        self.labels = self.data.iloc[:, 0].values.astype(np.int64)
        self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image = transforms.functional.to_pil_image(image)
        if self.transform:
            image = self.transform(image)
        return image, label


# -------------------------------
# Dataloader helper
# -------------------------------
def get_loader(dataset_choice, batch_size=16, csv_path=None):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    if dataset_choice == "clean":
        if not csv_path:
            raise ValueError("csv_path is required for cleaned MNIST.")
        ds = MNISTFromCSV(csv_path, transform=transform)
    elif dataset_choice == "combined":
        mnist = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        emnist = datasets.EMNIST(root="./data", split="digits", train=False, download=True, transform=transform)
        ds = ConcatDataset([mnist, emnist])
    else:
        ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    return DataLoader(ds, batch_size=batch_size, shuffle=False)

# -------------------------------
# Metrics
# -------------------------------
def compute_metrics(original, reconstructed, lpips_metric):
    original = original.squeeze().cpu().numpy()
    reconstructed = reconstructed.squeeze().cpu().numpy()
    psnr = peak_signal_noise_ratio(original, reconstructed, data_range=1.0)
    ssim = structural_similarity(original, reconstructed, data_range=1.0)
    with torch.no_grad():
        lp = lpips_metric(
            torch.tensor(original).unsqueeze(0).unsqueeze(0).to(DEVICE),
            torch.tensor(reconstructed).unsqueeze(0).unsqueeze(0).to(DEVICE),
        )
    return psnr, ssim, float(lp.item())

# -------------------------------
# AutoEncoder testing function
# -------------------------------
# -------------------------------
# AutoEncoder testing function (Modified for full visualization)
# -------------------------------
def test_autoencoder(dataset_choice="clean", csv_path='/home/user/Documents/Project 3P/archive/train.csv', num_samples=50):
    print(f"[TEST] Evaluating AutoEncoder on '{dataset_choice}' dataset...")
    device = DEVICE
    ae_path = os.path.join(MODEL_DIR, "autoencoder_final.pth")

    if not os.path.exists(ae_path):
        print("[ERROR] AutoEncoder model not found. Please train it first using train.py.")
        return

    # Load AE
    autoencoder = AutoEncoder().to(device)
    autoencoder.load_state_dict(torch.load(ae_path, map_location=device))
    autoencoder.eval()

    # LPIPS metric
    lpips_metric = LPIPS(net="vgg").to(device).eval()

    # Data
    # Note: We keep batch_size=1 for consistent per-sample metric calculation
    loader = get_loader(dataset_choice, batch_size=1, csv_path=csv_path)

    metrics = []
    # Lists to store numpy arrays for visualization
    orig_imgs, masked_imgs, recon_imgs = [], [], []

    with torch.no_grad():
        for i, (imgs, _) in enumerate(tqdm(loader, total=num_samples, desc="[Testing AutoEncoder]")):
            if i >= num_samples:
                break

            imgs = imgs.to(device)
            # Apply a random center mask for testing reconstruction
            masked = imgs.clone()
            masked[:, :, 10:18, 10:18] = 0.0

            recon, _, _ = autoencoder(masked)

            # --- Store for visualization ---
            orig_imgs.append(imgs[0].squeeze().cpu().numpy())
            masked_imgs.append(masked[0].squeeze().cpu().numpy())
            recon_imgs.append(recon[0].squeeze().cpu().numpy())
            # -------------------------------

            psnr, ssim, lp = compute_metrics(imgs, recon, lpips_metric)
            metrics.append({'psnr': psnr, 'ssim': ssim, 'lpips': lp})

    df = pd.DataFrame(metrics)
    summary = df.mean().to_dict()
    summary['num_samples'] = len(df)

    csv_out = os.path.join(MODEL_DIR, f"autoencoder_test_metrics_{dataset_choice}.csv")
    df.to_csv(csv_out, index=False)
    print(f"\n[RESULTS] AutoEncoder test on {dataset_choice}:")
    print(f"  → PSNR: {summary['psnr']:.4f}")
    print(f"  → SSIM: {summary['ssim']:.4f}")
    print(f"  → LPIPS: {summary['lpips']:.4f}")
    print(f"[INFO] Saved per-sample metrics to {csv_out}")

    # ===============================
    # MODIFIED Visualization Block
    # ===============================
    print(f"[INFO] Generating visualization for all {num_samples} samples...")
    
    # Create a figure with 3 rows (Original, Masked, Reconstructed) and num_samples columns
    fig, axes = plt.subplots(3, num_samples, figsize=(2 * num_samples, 6))

    for i in range(num_samples):
        # Original Image (Row 0)
        axes[0, i].imshow(orig_imgs[i], cmap="gray")
        axes[0, i].set_title(f"Orig {i+1}")
        axes[0, i].axis("off")

        # Masked Image (Row 1)
        axes[1, i].imshow(masked_imgs[i], cmap="gray")
        axes[1, i].set_title(f"Masked {i+1}")
        axes[1, i].axis("off")

        # Reconstructed Image (Row 2)
        axes[2, i].imshow(recon_imgs[i], cmap="gray")
        axes[2, i].set_title(f"Recon {i+1}")
        axes[2, i].axis("off")
        
    # Set titles for the rows for clarity (optional, but helpful)
    axes[0, 0].set_ylabel("Original", rotation=90, size='large')
    axes[1, 0].set_ylabel("Masked Input", rotation=90, size='large')
    axes[2, 0].set_ylabel("Reconstruction", rotation=90, size='large')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"autoencoder_all_{num_samples}_visual_{dataset_choice}.png"), dpi=150)
    plt.close()

    print(f"[INFO] All-sample reconstruction saved to models/autoencoder_all_{num_samples}_visual_{dataset_choice}.png")
    return summary

# -------------------------------
# Main
# -------------------------------
def main():
    print(f"🧪 Testing AutoEncoder on device: {DEVICE}")
    print("\nSelect dataset for testing:")
    print("1. Cleaned MNIST (CSV)")
    print("2. Standard MNIST")
    print("3. Combined MNIST + EMNIST")

    choice = input("Enter choice (1/2/3): ").strip()

    if choice == "1":
        csv_path = input("Enter path to cleaned MNIST CSV file: ").strip()
        dataset_choice = "clean"
    elif choice == "3":
        csv_path = None
        dataset_choice = "combined"
    else:
        csv_path = None
        dataset_choice = "mnist"

    num_samples = int(input("Number of samples to test (e.g., 50): ").strip() or 50)
    test_autoencoder(dataset_choice, csv_path, num_samples)
    print("\n✅ AutoEncoder testing complete.")

if __name__ == "__main__":
    main()
