# test_agent.py
# Test a trained (Feature-Aware) DQN agent on MNIST / EMNIST / clean dataset
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from lpips import LPIPS

# Local imports
from env import InpaintingEnv
from networks.autoencoder import AutoEncoder, Discriminator
from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent

# -----------------------
# Config
# -----------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
AGENT_PATH = os.path.join(MODEL_DIR, "dqn_agent_feature_hybrid_perceptual_ep200.pth")
AUTOENCODER_PATH = os.path.join(MODEL_DIR, "autoencoder_final.pth")
DISCRIMINATOR_PATH = os.path.join(MODEL_DIR, "discriminator_final.pth")

DATASET_CHOICE = "clean"   # "clean", "mnist", "combined"
CLEAN_CSV_PATH = "/home/user/Documents/Project 3P/archive/train.csv"
BATCH_SIZE = 1
USE_FEATURE_AWARE = True
REWARD_MODE = "hybrid_perceptual"
VISUALIZE = True

# -----------------------
# Dataset helpers
# -----------------------
class MNISTFromCSV(torch.utils.data.Dataset):
    def __init__(self, csv_path, transform=None):
        import pandas as pd
        self.data = pd.read_csv(csv_path)
        self.labels = self.data.iloc[:, 0].values.astype(np.int64)
        self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        img = transforms.functional.to_pil_image(img)
        if self.transform:
            img = self.transform(img)
        return img, label

def get_loader(dataset_choice=DATASET_CHOICE, batch_size=BATCH_SIZE, shuffle=False):
    transform = transforms.Compose([transforms.ToTensor()])
    if dataset_choice == "clean":
        if not os.path.exists(CLEAN_CSV_PATH):
            raise FileNotFoundError(f"CSV file not found: {CLEAN_CSV_PATH}")
        ds = MNISTFromCSV(CLEAN_CSV_PATH, transform=transform)
    elif dataset_choice == "combined":
        mn = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
        em = datasets.EMNIST(root="./data", split="digits", train=False, transform=transform, download=True)
        ds = ConcatDataset([mn, em])
    else:
        ds = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# -----------------------
# Visual helpers
# -----------------------
def show_result(orig, masked, result, title="Test Result"):
    plt.figure(figsize=(6,2))
    plt.subplot(1,3,1); plt.imshow(orig, cmap='gray'); plt.title("Original"); plt.axis('off')
    plt.subplot(1,3,2); plt.imshow(masked, cmap='gray'); plt.title("Masked"); plt.axis('off')
    plt.subplot(1,3,3); plt.imshow(result, cmap='gray'); plt.title("Result"); plt.axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# -----------------------
# Load models
# -----------------------
ae = AutoEncoder().to(DEVICE)
ae.load_state_dict(torch.load(AUTOENCODER_PATH, map_location=DEVICE))
ae.eval()
print("[INFO] Loaded AutoEncoder.")

disc = None
if os.path.exists(DISCRIMINATOR_PATH):
    disc = Discriminator().to(DEVICE)
    disc.load_state_dict(torch.load(DISCRIMINATOR_PATH, map_location=DEVICE))
    disc.eval()
    print("[INFO] Loaded Discriminator.")

# LPIPS metric
try:
    lpips_metric = LPIPS(net='vgg').to(DEVICE).eval()
except Exception:
    lpips_metric = None
    print("[WARN] LPIPS unavailable; perceptual reward will use MSE proxy.")

# Agent
agent_cls = FeatureAwareDQNAgent if USE_FEATURE_AWARE else DQNAgent
agent = agent_cls(action_size=28*28*2, ae=ae, learning_rate=0)  # LR=0 for testing
agent.load(AGENT_PATH)
agent.eval_mode = True
print(f"[INFO] Loaded agent from {AGENT_PATH}")

# -----------------------
# Test loop
# -----------------------
data_loader = get_loader(DATASET_CHOICE)
for idx, (img_t, _) in enumerate(data_loader):
    img_np = img_t.squeeze().numpy().astype(np.float32)

    # Random mask
    mh = np.random.randint(8,14)
    mw = np.random.randint(8,14)
    env = InpaintingEnv(img_np, ae=ae, discriminator=disc,
                        mask_size=(mh,mw), device=DEVICE,
                        reward_mode=REWARD_MODE, use_feature_guidance=USE_FEATURE_AWARE)
    if lpips_metric is not None:
        env.lpips = lpips_metric

    agent.set_high_intensity_pixels(env.high_intensity_pixels)

    state = env.reset()
    done = False
    ep_reward = 0.0
    steps = 0
    orig_display = env.original.copy()
    masked_display = env.current_image.copy()
    best_result = env.current_image.copy()
    best_reward = -float('inf')

    # Compute "maximum possible reward" (original vs original)
    env_max = InpaintingEnv(env.original.copy(), ae=ae, discriminator=disc,
                            mask_size=(0,0), device=DEVICE, reward_mode=REWARD_MODE,
                            use_feature_guidance=False)
    max_reward = env_max.compute_reward(env.original.copy())  # original vs original
    print(f"[INFO] Maximum possible reward for this image: {max_reward:.3f}")

    while not done:
        # Ensure AE gets 1 channel
        st_t = torch.FloatTensor(state)
        if st_t.ndim == 3 and st_t.shape[0] > 1:
            st_t = st_t[0:1]  # take only the first channel
        st_t = st_t.unsqueeze(0).to(DEVICE)  # shape: [1,1,28,28]

        ae_features = None
        with torch.no_grad():
            try:
                _, features, _ = ae(st_t)
                ae_features = features.get('final_features', None)
                if ae_features is not None:
                    ae_features = ae_features.squeeze().cpu().numpy()
            except Exception:
                ae_features = None

        feature_guidance = None
        if USE_FEATURE_AWARE:
            try:
                feature_guidance = env.get_feature_guidance(torch.FloatTensor(state).unsqueeze(0).to(DEVICE))
            except Exception:
                feature_guidance = None

        available_actions = env.get_available_actions()
        if len(available_actions) == 0:
            break

        action = agent.act(state, available_actions, ae_features, feature_guidance) if USE_FEATURE_AWARE else agent.act(state, available_actions, ae_features)
        next_state, reward, done, _ = env.step(action)

        state = next_state
        ep_reward += reward
        steps += 1

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_result = env.current_image.copy()

        if steps > 2000:
            break

    print(f"[Test {idx+1}] Reward: {ep_reward:.3f}, Steps: {steps}, Max Reward: {max_reward:.3f}")
    if VISUALIZE:
        show_result(orig_display, masked_display, best_result, title=f"Reward: {ep_reward:.3f}")

    if idx >= 14:  # test only first 5 images
        break
