# train.py
# Unified training pipeline for AutoEncoder + Dueling-DQN on MNIST/EMNIST datasets

import os
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, Dataset
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from lpips import LPIPS

# Local imports
from env import InpaintingEnv
from networks.autoencoder import AutoEncoder, Discriminator
from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent

# ------------------------
# Configurable parameters
# ------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# AutoEncoder
AE_LR = 1e-4
AE_BATCH = 32
AE_EPOCHS = 5

# DQN
DQN_LR = 1e-4
DQN_EPISODES = 200
DQN_SAVE_FREQ = 50
DQN_UPDATE_FREQ = 4

# ------------------------
# Dataset Options
# ------------------------
class MNISTFromCSV(Dataset):
    """Custom dataset for cleaned MNIST CSV."""
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        self.labels = self.data.iloc[:, 0].values.astype(np.int64)
        self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        img = transforms.functional.to_pil_image(img)
        if self.transform:
            img = self.transform(img)
        return img, label


def get_clean_mnist_dataloader(csv_path, batch_size=AE_BATCH, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = MNISTFromCSV(csv_path, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_mnist_dataloader(batch_size=AE_BATCH, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_emnist_dataloader(batch_size=AE_BATCH, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.EMNIST(root="./data", split="digits", train=True, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_combined_dataloader(batch_size=AE_BATCH, shuffle=True):
    mn = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
    em = datasets.EMNIST(root="./data", split="digits", train=True, download=True, transform=transforms.ToTensor())
    combined = ConcatDataset([mn, em])
    return DataLoader(combined, batch_size=batch_size, shuffle=shuffle)

# ------------------------
# Masking helper
# ------------------------
def create_masked_inputs(images, mask_type='mixed', mask_size_range=(6, 12), scatter_fraction=0.05):
    batch_size, _, height, width = images.shape
    masks = torch.ones_like(images)
    masked_images = images.clone()

    for i in range(batch_size):
        choice = mask_type
        if mask_type == 'mixed':
            choice = random.choice(['rectangular', 'scattered'])

        if choice == 'rectangular':
            mh = random.randint(mask_size_range[0], mask_size_range[1])
            mw = random.randint(mask_size_range[0], mask_size_range[1])
            sr = random.randint(0, height - mh)
            sc = random.randint(0, width - mw)
            masks[i, :, sr:sr+mh, sc:sc+mw] = 0.0
            masked_images[i, :, sr:sr+mh, sc:sc+mw] = 0.0

        elif choice == 'scattered':
            num_scatter = int(height * width * scatter_fraction)
            ys = torch.randint(0, height, (num_scatter,))
            xs = torch.randint(0, width, (num_scatter,))
            masked_images[i, :, ys, xs] = 0.0
            masks[i, :, ys, xs] = 0.0

    return masked_images, masks


def save_csv_history(history, filename):
    pd.DataFrame(history).to_csv(filename, index=False)
    print(f"[INFO] Saved history to {filename}")

# ------------------------
# AutoEncoder Training
# ------------------------
def train_autoencoder(dataset_choice="clean", csv_path=None, num_epochs=AE_EPOCHS, batch_size=AE_BATCH):
    print(f"[AE] Starting AutoEncoder training on '{dataset_choice}' dataset...")
    device = DEVICE
    ae = AutoEncoder().to(device)
    disc = Discriminator().to(device)
    ae_opt = optim.Adam(ae.parameters(), lr=AE_LR)
    disc_opt = optim.Adam(disc.parameters(), lr=AE_LR)

    # Select dataset
    if dataset_choice == "clean":
        if not csv_path:
            raise ValueError("csv_path must be provided for cleaned MNIST dataset.")
        train_loader = get_clean_mnist_dataloader(csv_path, batch_size=batch_size)
    elif dataset_choice == "combined":
        train_loader = get_combined_dataloader(batch_size=batch_size)
    else:
        train_loader = get_mnist_dataloader(batch_size=batch_size)

    history = {'epoch': [], 'ae_loss': [], 'disc_loss': [], 'recon_loss': [], 'adv_loss': [], 'perc_loss': [], 'timestamp': []}

    for epoch in range(num_epochs):
        ae.train()
        disc.train()
        total_ae_loss = total_disc_loss = total_recon = total_adv = total_perc = 0.0
        loop = tqdm(train_loader, desc=f"AE Epoch {epoch+1}/{num_epochs}")

        for images, _ in loop:
            images = images.to(device)
            masked_imgs, masks = create_masked_inputs(images)
            ae_input = masked_imgs  # The AE expects [B,1,28,28]

            # --- Train Discriminator ---
            disc_opt.zero_grad()
            real_out = disc(images)
            real_loss = torch.mean((real_out - 1) ** 2)
            with torch.no_grad():
                fake_recon, _, _ = ae(ae_input)
            fake_out = disc(fake_recon.detach())
            fake_loss = torch.mean(fake_out ** 2)
            disc_loss = (real_loss + fake_loss) * 0.5
            disc_loss.backward()
            disc_opt.step()

            # --- Train AutoEncoder ---
            ae_opt.zero_grad()
            recon, _, _ = ae(ae_input)
            ae_loss, comps = ae.get_joint_loss(recon, images, disc, real_labels=None)
            ae_loss.backward()
            ae_opt.step()

            total_ae_loss += comps['total']
            total_disc_loss += disc_loss.item()
            total_recon += comps['reconstruction']
            total_adv += comps['adversarial']
            total_perc += comps['perceptual']

            loop.set_postfix({
                'AE_Total': f"{comps['total']:.4f}",
                'Disc': f"{disc_loss.item():.4f}",
                'Recon': f"{comps['reconstruction']:.4f}"
            })

        # Epoch summary
        n = len(train_loader)
        history['epoch'].append(epoch + 1)
        history['ae_loss'].append(total_ae_loss / n)
        history['disc_loss'].append(total_disc_loss / n)
        history['recon_loss'].append(total_recon / n)
        history['adv_loss'].append(total_adv / n)
        history['perc_loss'].append(total_perc / n)
        history['timestamp'].append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"[AE] Epoch {epoch+1} done: AE={history['ae_loss'][-1]:.4f} Disc={history['disc_loss'][-1]:.4f}")

        if (epoch + 1) % 5 == 0:
            torch.save(ae.state_dict(), os.path.join(MODEL_DIR, f"autoencoder_epoch_{epoch+1}.pth"))
            torch.save(disc.state_dict(), os.path.join(MODEL_DIR, f"discriminator_epoch_{epoch+1}.pth"))

    torch.save(ae.state_dict(), os.path.join(MODEL_DIR, "autoencoder_final.pth"))
    torch.save(disc.state_dict(), os.path.join(MODEL_DIR, "discriminator_final.pth"))
    save_csv_history(history, os.path.join(MODEL_DIR, "ae_training_history.csv"))

    print("[AE] AutoEncoder training completed.")
    return ae, disc


# ------------------------
# Main Entry
# ------------------------
def main():
    print(f"🧠 Using device: {DEVICE}")
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Choose dataset
    print("\nSelect dataset for training:")
    print("1. Cleaned MNIST (CSV)")
    print("2. Standard MNIST")
    print("3. Combined MNIST + EMNIST")
    choice = input("Enter choice (1/2/3): ").strip()

    if choice == "1":
        csv_path = input("Enter path to cleaned MNIST CSV file: ").strip()
        ae, disc = train_autoencoder(dataset_choice="clean", csv_path=csv_path)
    elif choice == "3":
        ae, disc = train_autoencoder(dataset_choice="combined")
    else:
        ae, disc = train_autoencoder(dataset_choice="mnist")

    print("\n✅ AutoEncoder & Discriminator training completed successfully.")
    print("You can now run `test.py` to evaluate or `train_dqn_agent()` to train the agent.\n")


if __name__ == "__main__":
    main()
