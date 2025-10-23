# train_agent_full_clean.py
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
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
os.makedirs(MODEL_DIR, exist_ok=True)

NUM_EPISODES = 200
DQN_UPDATE_FREQ = 4
TARGET_UPDATE_FREQ = 1000
SAVE_EVERY = 50
BATCH_SIZE = 32
ACTION_DIMENSIONS = 2
ACTION_SIZE = 28 * 28 * ACTION_DIMENSIONS
DQN_LR = 3e-5

USE_FEATURE_AWARE = True
REWARD_MODE = "hybrid_perceptual" # 
DATASET_CHOICE = "mnist"
VISUALIZE = True

LOG_CSV = os.path.join(MODEL_DIR, f"dqn_training_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}.csv")
CHECKPOINT_PREFIX = os.path.join(MODEL_DIR, f"dqn_agent_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}")

# -----------------------
# Dataset helpers
# -----------------------
class MNISTFromCSV(Dataset):
    def __init__(self, csv_path, transform=None):
        import pandas as pd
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

def get_loader(dataset_choice=DATASET_CHOICE, batch_size=1, shuffle=True):
    transform = transforms.Compose([transforms.ToTensor()])
    if dataset_choice == "combined":
        mn = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
        em = datasets.EMNIST(root="./data", split="digits", train=True, transform=transform, download=True)
        ds = ConcatDataset([mn, em])
    elif dataset_choice == "emnist":
        ds = datasets.EMNIST(root="./data", split="digits", train=True, transform=transform, download=True)
    elif dataset_choice == "clean_mnist":
        csv_path = "/home/user/Documents/Project 3P/archive/train.csv"
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found at {csv_path}")
        ds = MNISTFromCSV(csv_path, transform=transform)
    else:
        ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# -----------------------
# LPIPS helper
# -----------------------
_LPIPS_INSTANCE = None
def get_lpips():
    global _LPIPS_INSTANCE
    if _LPIPS_INSTANCE is None:
        try:
            _LPIPS_INSTANCE = LPIPS(net='vgg').to(DEVICE).eval()
        except Exception as e:
            print(f"[WARN] LPIPS unavailable ({e}). Using MSE proxy.")
            _LPIPS_INSTANCE = None
    return _LPIPS_INSTANCE

# -----------------------
# Load AutoEncoder
# -----------------------
def load_autoencoder():
    ae_path = os.path.join(MODEL_DIR, "autoencoder_final.pth")
    disc_path = os.path.join(MODEL_DIR, "discriminator_final.pth")

    ae, disc = None, None
    if os.path.exists(ae_path):
        ae = AutoEncoder().to(DEVICE)
        ae.load_state_dict(torch.load(ae_path, map_location=DEVICE))
        ae.eval()
    else:
        raise FileNotFoundError("AutoEncoder checkpoint missing.")

    if os.path.exists(disc_path):
        disc = Discriminator().to(DEVICE)
        disc.load_state_dict(torch.load(disc_path, map_location=DEVICE))
        disc.eval()

    return ae, disc

# -----------------------
# Enhanced Visualization
# -----------------------
def init_enhanced_visual():
    plt.ion()
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle(f'DQN Training Progress (Reward: {REWARD_MODE})', fontsize=14, fontweight='bold')
    # Top row images
    visual_objects = {}
    visual_objects['orig_im'] = axs[0,0].imshow(np.zeros((28,28)), cmap='gray', vmin=0, vmax=1); axs[0,0].axis('off'); axs[0,0].set_title("Original")
    visual_objects['init_im'] = axs[0,1].imshow(np.zeros((28,28)), cmap='gray', vmin=0, vmax=1); axs[0,1].axis('off'); axs[0,1].set_title("Initial Masked")
    visual_objects['curr_im'] = axs[0,2].imshow(np.zeros((28,28)), cmap='gray', vmin=0, vmax=1); axs[0,2].axis('off'); axs[0,2].set_title("Current")
    visual_objects['best_im'] = axs[1,0].imshow(np.zeros((28,28)), cmap='gray', vmin=0, vmax=1); axs[1,0].axis('off'); axs[1,0].set_title("Best")
    # Loss and reward
    visual_objects['loss_ax'] = axs[1,1]; visual_objects['loss_line'], = visual_objects['loss_ax'].plot([], [], 'b-'); visual_objects['loss_ax'].set_title("Loss"); visual_objects['loss_ax'].set_xlabel("Episode"); visual_objects['loss_ax'].set_ylabel("Loss")
    visual_objects['reward_ax'] = axs[1,2]; visual_objects['reward_line'], = visual_objects['reward_ax'].plot([], [], 'r-'); visual_objects['reward_ax'].set_title("Reward"); visual_objects['reward_ax'].set_xlabel("Episode"); visual_objects['reward_ax'].set_ylabel("Reward")
    plt.tight_layout(); fig.canvas.draw(); fig.canvas.flush_events()
    return fig, axs, visual_objects

def update_enhanced_visual(fig, visual_objects, orig, init, curr, best, episodes, losses, rewards):
    visual_objects['orig_im'].set_data(orig)
    visual_objects['init_im'].set_data(init)
    visual_objects['curr_im'].set_data(curr)
    visual_objects['best_im'].set_data(best)

    if len(losses) > 0:
        loss_x = np.arange(len(losses))
        visual_objects['loss_line'].set_data(loss_x, losses)
        visual_objects['loss_ax'].relim()
        visual_objects['loss_ax'].autoscale_view()

    if len(rewards) > 0:
        reward_x = np.arange(len(rewards))
        visual_objects['reward_line'].set_data(reward_x, rewards)
        visual_objects['reward_ax'].relim()
        visual_objects['reward_ax'].autoscale_view()

    fig.canvas.draw()
    fig.canvas.flush_events()

def save_enhanced_visual_example(orig, init, curr, best, tag):
    out = os.path.join(MODEL_DIR, f"dqn_visual_ep{tag}.png")
    plt.figure(figsize=(10,6))
    plt.subplot(2,2,1); plt.imshow(orig, cmap='gray'); plt.title("Original"); plt.axis('off')
    plt.subplot(2,2,2); plt.imshow(init, cmap='gray'); plt.title("Initial Masked"); plt.axis('off')
    plt.subplot(2,2,3); plt.imshow(curr, cmap='gray'); plt.title("Current"); plt.axis('off')
    plt.subplot(2,2,4); plt.imshow(best, cmap='gray'); plt.title("Best"); plt.axis('off')
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f"[INFO] Saved visualization to {out}")

# -----------------------
# Save checkpoint
# -----------------------
def save_checkpoint(agent, episode):
    path = f"{CHECKPOINT_PREFIX}_ep{episode}.pth"
    agent.save(path)
    print(f"[INFO] Saved agent checkpoint to {path}")

# -----------------------
# Training loop
# -----------------------
def train_agent(num_episodes=NUM_EPISODES, dataset_choice=DATASET_CHOICE,
                use_feature_aware=USE_FEATURE_AWARE, reward_mode=REWARD_MODE,
                visualize=VISUALIZE):

    ae, disc = load_autoencoder()
    lpips_metric = get_lpips()
    agent = FeatureAwareDQNAgent(ACTION_SIZE, ae, learning_rate=DQN_LR, device=DEVICE) if use_feature_aware \
            else DQNAgent(ACTION_SIZE, ae, learning_rate=DQN_LR, device=DEVICE)
    agent.target_update_freq = TARGET_UPDATE_FREQ

    data_loader = get_loader(dataset_choice, batch_size=1)
    data_iter = iter(data_loader)

    if visualize:
        fig, axs, visual_objects = init_enhanced_visual()
        best_reward, best_image = -float('inf'), None
    else:
        fig = axs = visual_objects = None
        best_reward, best_image = -float('inf'), None

    metrics_rows, losses, rewards_history, episodes_list = [], [], [], []
    global_step = 0

    for ep in range(num_episodes):
        try:
            img_t, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            img_t, _ = next(data_iter)
        img_np = img_t.squeeze().numpy().astype(np.float32)

        mh, mw = random.randint(8, 14), random.randint(8, 14)
        env = InpaintingEnv(img_np, ae=ae, discriminator=disc,
                            mask_size=(mh, mw), device=DEVICE,
                            reward_mode=reward_mode, use_feature_guidance=use_feature_aware)
        if lpips_metric: env.lpips = lpips_metric
        agent.set_high_intensity_pixels(env.high_intensity_pixels)

        state, done, ep_reward, ep_steps, recent_losses = env.reset(), False, 0.0, 0, []
        orig_display, init_display = env.original.copy(), env.current_image.copy()
        current_best = init_display.copy()

        while not done:
            ae_features, feature_guidance = None, None
            with torch.no_grad():
                image_only = torch.FloatTensor(state[0:1]).unsqueeze(0).to(DEVICE)
                recon, features, fg_out = ae(image_only)
                ae_features = features.get('final_features', None)
                if ae_features is not None: ae_features = ae_features.squeeze().cpu().numpy()
                if use_feature_aware and fg_out:
                    fg_map = fg_out.get('feature_guidance_map', None)
                    if fg_map is not None:
                        feature_guidance = {'feature_guidance_map': fg_map.squeeze().cpu().numpy()}

            available_actions = env.get_available_actions()
            if len(available_actions) == 0: break
            action = agent.act(state, available_actions, ae_features, feature_guidance) if use_feature_aware \
                     else agent.act(state, available_actions, ae_features)

            next_state, reward, done, _ = env.step(action)

            next_ae_features = None
            with torch.no_grad():
                _, next_features, _ = ae(torch.FloatTensor(next_state[0:1]).unsqueeze(0).to(DEVICE))
                next_ae_features = next_features.get('final_features', None)
                if next_ae_features is not None: next_ae_features = next_ae_features.squeeze().cpu().numpy()

            if use_feature_aware:
                agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features, feature_guidance)
            else:
                agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features)

            if global_step % DQN_UPDATE_FREQ == 0 and len(agent.memory) >= agent.batch_size:
                loss = agent.replay()
                if loss is not None:
                    loss_val = loss.item() if hasattr(loss, 'item') else loss
                    recent_losses.append(loss_val)
                    losses.append(loss_val)

            if hasattr(agent, "learning_steps") and agent.learning_steps % agent.target_update_freq == 0 and agent.learning_steps > 0:
                agent.update_target_network()

            state = next_state
            ep_reward += reward
            ep_steps += 1
            global_step += 1

            if reward > 0 and ep_reward > best_reward:
                best_reward = ep_reward
                best_image = env.current_image.copy()
                current_best = best_image.copy()

            if ep_steps > 2000: break

        agent.end_episode()
        metrics = env.get_current_metrics() if hasattr(env, "get_current_metrics") else {}
        avg_loss = np.mean(recent_losses) if recent_losses else 0.0
        metrics_rows.append({
            "episode": ep + 1,
            "reward": float(ep_reward),
            "steps": int(ep_steps),
            "psnr": float(metrics.get("psnr",0.0)),
            "ssim": float(metrics.get("ssim",0.0)),
            "lpips": float(metrics.get("lpips",0.0) if metrics.get("lpips") else 0.0),
            "epsilon": float(agent.epsilon if hasattr(agent,"epsilon") else 0.0),
            "loss": float(avg_loss),
            "remaining_pixels": int(metrics.get("remaining_pixels",0)),
            "timestamp": datetime.now().isoformat()
        })

        rewards_history.append(float(ep_reward))
        episodes_list.append(ep+1)

        if visualize:
            update_enhanced_visual(fig, visual_objects, orig_display, init_display, env.current_image, current_best,
                                   episodes_list, losses, rewards_history)
            save_enhanced_visual_example(orig_display, init_display, env.current_image, current_best, ep+1)

        if (ep+1) % 10 == 0 or ep == 0:
            recent_avg = np.mean([r["reward"] for r in metrics_rows[-10:]]) if len(metrics_rows)>=1 else ep_reward
            recent_loss = np.mean([r["loss"] for r in metrics_rows[-10:]]) if len(metrics_rows)>=1 else 0.0
            print(f"[EP {ep+1}/{num_episodes}] reward={ep_reward:.3f} steps={ep_steps} avg10_reward={recent_avg:.3f} avg10_loss={recent_loss:.3f} eps={agent.epsilon:.3f}")

        if (ep+1) % SAVE_EVERY == 0 or ep == num_episodes - 1:
            save_checkpoint(agent, ep+1)

    df = pd.DataFrame(metrics_rows)
    df.to_csv(LOG_CSV, index=False)
    print(f"[INFO] Training complete. Metrics saved to {LOG_CSV}")
    print(f"Average reward: {df['reward'].mean():.3f}, PSNR: {df['psnr'].mean():.3f}, SSIM: {df['ssim'].mean():.3f}, Loss: {df['loss'].mean():.3f}, Final eps: {agent.epsilon:.3f}")
    return agent, df

# -----------------------
# CLI runner
# -----------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train DQN Agents for Image Inpainting')
    parser.add_argument('--dataset', type=str, default=DATASET_CHOICE,
                        choices=['mnist','emnist','combined','clean_mnist'])
    parser.add_argument('--agents', nargs='+', default=['feature'],
                        choices=['standard','feature'], help="Which agents to train")
    parser.add_argument('--reward', nargs='+', default=[REWARD_MODE],
                        choices=['psnr_delta','ssim_delta','lpips_delta','hybrid_perceptual','hybrid_adaptive'],
                        help="Which reward modes to use")
    parser.add_argument('--episodes', type=int, default=NUM_EPISODES)
    args = parser.parse_args()


    for agent_type in args.agents:
        use_feature_aware = True if agent_type == 'feature' else False
        for reward_mode in args.reward:
            print(f"\n[INFO] Training {agent_type} agent with reward: {reward_mode}")
            agent, metrics_df = train_agent(
                num_episodes=args.episodes,
                dataset_choice=args.dataset,
                use_feature_aware=use_feature_aware,
                reward_mode=reward_mode,
                visualize=VISUALIZE
            )
            print(metrics_df.tail().to_string(index=False))




# # train_agent_full.py
# # Full DQN agent training loop using pretrained AutoEncoder for feature-aware inpainting

# import os
# import random
# import numpy as np
# import torch
# import torch.optim as optim
# from torch.utils.data import DataLoader, ConcatDataset, Dataset
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# import pandas as pd
# from datetime import datetime
# from lpips import LPIPS

# # Local imports
# from env import InpaintingEnv
# from networks.autoencoder import AutoEncoder, Discriminator
# from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent

# # -----------------------
# # Config
# # -----------------------
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# MODEL_DIR = "models"
# os.makedirs(MODEL_DIR, exist_ok=True)

# NUM_EPISODES = 200
# DQN_UPDATE_FREQ = 4
# TARGET_UPDATE_FREQ = 1000
# SAVE_EVERY = 50
# BATCH_SIZE = 32
# ACTION_DIMENSIONS = 2
# ACTION_SIZE = 28 * 28 * ACTION_DIMENSIONS
# DQN_LR = 3e-5

# USE_FEATURE_AWARE = True
# REWARD_MODE = "hybrid_perceptual"

# # Dataset options: "mnist", "emnist", "combined", "clean_mnist"
# DATASET_CHOICE = "mnist"
# VISUALIZE = True
# VISUAL_EVERY = 1

# LOG_CSV = os.path.join(MODEL_DIR, f"dqn_training_history_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}.csv")
# CHECKPOINT_PREFIX = os.path.join(MODEL_DIR, f"dqn_agent_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}")

# # -----------------------
# # Dataset helpers
# # -----------------------
# class MNISTFromCSV(Dataset):
#     def __init__(self, csv_path, transform=None):
#         import pandas as pd
#         self.data = pd.read_csv(csv_path)
#         self.transform = transform
#         self.labels = self.data.iloc[:, 0].values.astype(np.int64)
#         self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         img = self.images[idx]
#         label = self.labels[idx]
#         img = transforms.functional.to_pil_image(img)
#         if self.transform:
#             img = self.transform(img)
#         return img, label

# def get_loader(dataset_choice=DATASET_CHOICE, batch_size=1, shuffle=True):
#     transform = transforms.Compose([transforms.ToTensor()])
    
#     if dataset_choice == "combined":
#         print("[INFO] Loading combined MNIST + EMNIST dataset...")
#         mn = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
#         em = datasets.EMNIST(root="./data", split="digits", train=True, transform=transform, download=True)
#         ds = ConcatDataset([mn, em])
#         print(f"[INFO] Combined dataset size: {len(ds)} samples")
#     elif dataset_choice == "emnist":
#         print("[INFO] Loading EMNIST dataset...")
#         ds = datasets.EMNIST(root="./data", split="digits", train=True, transform=transform, download=True)
#         print(f"[INFO] EMNIST dataset size: {len(ds)} samples")
#     elif dataset_choice == "clean_mnist":
#         print("[INFO] Loading clean MNIST from CSV...")
#         csv_path = "/home/user/Documents/Project 3P/archive/train.csv"  # TODO: add to config file
#         if not os.path.exists(csv_path):
#             raise FileNotFoundError(f"Clean MNIST CSV not found at {csv_path}")
#         ds = MNISTFromCSV(csv_path, transform=transform)
#         print(f"[INFO] Clean MNIST dataset size: {len(ds)} samples")
#     else:  # mnist
#         print("[INFO] Loading MNIST dataset...")
#         ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
#         print(f"[INFO] MNIST dataset size: {len(ds)} samples")
    
#     return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# # -----------------------
# # Enhanced Visual helpers
# # -----------------------
# def init_enhanced_visual():
#     plt.ion()
#     fig, axs = plt.subplots(2, 3, figsize=(12, 8))
#     fig.suptitle(f'DQN Training Progress (Reward: {REWARD_MODE})', fontsize=14, fontweight='bold')
    
#     # Top row: images
#     orig_im = axs[0, 0].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
#     axs[0, 0].set_title("Original"); axs[0, 0].axis('off')

#     init_im = axs[0, 1].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
#     axs[0, 1].set_title("Initial (masked)"); axs[0, 1].axis('off')

#     curr_im = axs[0, 2].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
#     axs[0, 2].set_title("Current"); axs[0, 2].axis('off')

#     # Bottom row: best + loss + reward
#     best_im = axs[1, 0].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
#     axs[1, 0].set_title("Best (by reward)"); axs[1, 0].axis('off')

#     loss_ax = axs[1, 1]
#     loss_line, = loss_ax.plot([], [], 'b-', linewidth=2)
#     loss_ax.set_title("DQN Loss"); loss_ax.set_xlabel("Episode"); loss_ax.set_ylabel("Loss")
#     loss_ax.grid(True, alpha=0.3)

#     reward_ax = axs[1, 2]
#     reward_line, = reward_ax.plot([], [], 'r-', linewidth=2)
#     reward_ax.set_title("Episode Reward"); reward_ax.set_xlabel("Episode"); reward_ax.set_ylabel("Reward")
#     reward_ax.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     fig.canvas.draw()
#     fig.canvas.flush_events()
    
#     return fig, axs, {
#         'orig_im': orig_im, 'init_im': init_im, 'curr_im': curr_im, 
#         'best_im': best_im, 'loss_line': loss_line, 'reward_line': reward_line,
#         'loss_ax': loss_ax, 'reward_ax': reward_ax
#     }

# def update_enhanced_visual(fig, axs, visual_objects, orig, init, curr, best, episodes, losses, rewards):
#     # Update images
#     visual_objects['orig_im'].set_data(orig)
#     visual_objects['init_im'].set_data(init)
#     visual_objects['curr_im'].set_data(curr)
#     visual_objects['best_im'].set_data(best)
    
#     # Update loss plot - ensure same length
#     if len(losses) > 0 and len(episodes) >= len(losses):
#         valid_episodes = episodes[:len(losses)]
#         visual_objects['loss_line'].set_data(valid_episodes, losses)
#         visual_objects['loss_ax'].relim()
#         visual_objects['loss_ax'].autoscale_view()
    
#     # Update reward plot - ensure same length
#     if len(rewards) > 0 and len(episodes) >= len(rewards):
#         valid_episodes = episodes[:len(rewards)]
#         visual_objects['reward_line'].set_data(valid_episodes, rewards)
#         visual_objects['reward_ax'].relim()
#         visual_objects['reward_ax'].autoscale_view()
    
#     fig.canvas.draw()
#     fig.canvas.flush_events()

# def save_enhanced_visual_example(orig, init, curr, best, tag, reward_mode):
#     out = os.path.join(MODEL_DIR, f"dqn_enhanced_example_{tag}.png")
#     plt.figure(figsize=(10, 6))
    
#     plt.subplot(2, 2, 1); plt.imshow(orig, cmap='gray'); plt.title("Original"); plt.axis('off')
#     plt.subplot(2, 2, 2); plt.imshow(init, cmap='gray'); plt.title("Initial (masked)"); plt.axis('off')
#     plt.subplot(2, 2, 3); plt.imshow(curr, cmap='gray'); plt.title("Current Result"); plt.axis('off')
#     plt.subplot(2, 2, 4); plt.imshow(best, cmap='gray'); plt.title("Best Result"); plt.axis('off')
    
#     plt.suptitle(f'Inpainting Results - Episode {tag} (Reward: {reward_mode})', fontsize=12)
#     plt.tight_layout()
#     plt.savefig(out, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"[INFO] Saved enhanced visualization to {out}")

# # -----------------------
# # Model loading (Fixed - load LPIPS only once)
# # -----------------------
# # Global LPIPS instance to avoid reloading
# _LPIPS_INSTANCE = None

# def get_lpips():
#     global _LPIPS_INSTANCE
#     if _LPIPS_INSTANCE is None:
#         try:
#             print("Setting up [LPIPS] perceptual loss (loading once)...")
#             _LPIPS_INSTANCE = LPIPS(net='vgg').to(DEVICE).eval()
#             print("[INFO] LPIPS loaded successfully")
#         except Exception as e:
#             print(f"[WARN] LPIPS unavailable: {e}; perceptual reward will use MSE proxy.")
#             _LPIPS_INSTANCE = None
#     return _LPIPS_INSTANCE

# def load_autoencoder():
#     ae_path = os.path.join(MODEL_DIR, "autoencoder_final.pth")
#     disc_path = os.path.join(MODEL_DIR, "discriminator_final.pth")
#     ae, disc = None, None
#     if os.path.exists(ae_path):
#         ae = AutoEncoder().to(DEVICE)
#         ae.load_state_dict(torch.load(ae_path, map_location=DEVICE))
#         ae.eval()
#         print("[INFO] Loaded AutoEncoder:", ae_path)
#     else:
#         raise FileNotFoundError("AutoEncoder checkpoint missing. Train AE first.")

#     if os.path.exists(disc_path):
#         disc = Discriminator().to(DEVICE)
#         disc.load_state_dict(torch.load(disc_path, map_location=DEVICE))
#         disc.eval()
#         print("[INFO] Loaded Discriminator:", disc_path)
#     else:
#         print("[WARN] Discriminator checkpoint not found, continuing without it.")

#     return ae, disc

# # -----------------------
# # Save checkpoint
# # -----------------------
# def save_checkpoint(agent, episode):
#     path = f"{CHECKPOINT_PREFIX}_ep{episode}.pth"
#     agent.save(path)
#     print(f"[INFO] Saved agent checkpoint to {path}")

# # -----------------------
# # Training loop
# # -----------------------
# def train_agent(
#     num_episodes=NUM_EPISODES,
#     dataset_choice=DATASET_CHOICE,
#     use_feature_aware=USE_FEATURE_AWARE,
#     reward_mode=REWARD_MODE,
#     visualize=VISUALIZE
# ):
#     # Load models once
#     ae, disc = load_autoencoder()
#     lpips_metric = get_lpips()

#     # Agent
#     agent = FeatureAwareDQNAgent(ACTION_SIZE, ae, learning_rate=DQN_LR, device=DEVICE) if use_feature_aware \
#             else DQNAgent(ACTION_SIZE, ae, learning_rate=DQN_LR, device=DEVICE)
#     agent.target_update_freq = TARGET_UPDATE_FREQ

#     # Data loader
#     data_loader = get_loader(dataset_choice, batch_size=1, shuffle=True)
#     data_iter = iter(data_loader)

#     # Enhanced visual setup
#     if visualize:
#         fig, axs, visual_objects = init_enhanced_visual()
#         best_reward = -float('inf')
#         best_image = None
#     else:
#         fig = axs = visual_objects = None
#         best_reward = -float('inf')
#         best_image = None

#     metrics_rows = []
#     global_step = 0
#     losses = []
#     rewards_history = []
#     episodes_list = []

#     print(f"\n[INFO] Starting training with:")
#     print(f"  - Dataset: {dataset_choice}")
#     print(f"  - Agent: {'Feature-Aware' if use_feature_aware else 'Standard'}")
#     print(f"  - Reward mode: {reward_mode}")
#     print(f"  - Feature guidance: {use_feature_aware and ae is not None}")
#     print(f"  - LPIPS available: {lpips_metric is not None}\n")

#     for ep in range(num_episodes):
#         try:
#             img_t, _ = next(data_iter)
#         except StopIteration:
#             data_iter = iter(data_loader)
#             img_t, _ = next(data_iter)

#         img_np = img_t.squeeze().numpy().astype(np.float32)

#         # Random mask
#         mh = random.randint(8, 14)
#         mw = random.randint(8, 14)
#         env = InpaintingEnv(img_np, ae=ae, discriminator=disc,
#                             mask_size=(mh, mw), device=DEVICE,
#                             reward_mode=reward_mode, use_feature_guidance=use_feature_aware)
        
#         # Set LPIPS once for the environment
#         if lpips_metric:
#             env.lpips = lpips_metric

#         agent.set_high_intensity_pixels(env.high_intensity_pixels)

#         state = env.reset()
#         done = False
#         ep_reward = 0.0
#         ep_steps = 0
#         recent_losses = []

#         orig_display = env.original.copy()
#         init_display = env.current_image.copy()  # Initial masked state
#         current_best = init_display.copy()

#         while not done:
#             # Extract AE features and feature guidance from the trained AutoEncoder
#             ae_features = None
#             feature_guidance = None
            
#             with torch.no_grad():
#                 # Use only the image part (first channel) for AE - this is correct
#                 image_only = torch.FloatTensor(state[0:1]).unsqueeze(0).to(DEVICE)  # [1, 1, 28, 28]
#                 try:
#                     # Get reconstruction, features, and feature guidance from the trained AE
#                     recon, features, feature_guidance_output = ae(image_only)
                    
#                     # Extract AE features for the agent
#                     ae_features = features.get('final_features', None)
#                     if ae_features is not None:
#                         ae_features = ae_features.squeeze().cpu().numpy()
                    
#                     # Extract feature guidance map for feature-aware agent
#                     if use_feature_aware and feature_guidance_output is not None:
#                         feature_guidance_map = feature_guidance_output.get('feature_guidance_map', None)
#                         if feature_guidance_map is not None:
#                             feature_guidance = {
#                                 'feature_guidance_map': feature_guidance_map.squeeze().cpu().numpy()
#                             }
#                             if ep == 0 and ep_steps == 0:  # Only print once
#                                 print(f"[DEBUG] Feature guidance map shape: {feature_guidance_map.shape}")
#                                 print(f"[DEBUG] AE features shape: {ae_features.shape}")
#                                 print("[DEBUG] Feature guidance successfully extracted from trained AutoEncoder")
                    
#                 except Exception as e:
#                     if ep == 0 and ep_steps == 0:  # Only print once
#                         print(f"[DEBUG] AutoEncoder processing: {e}")

#             available_actions = env.get_available_actions()
#             if len(available_actions) == 0:
#                 break

#             action = agent.act(state, available_actions, ae_features, feature_guidance) if use_feature_aware \
#                      else agent.act(state, available_actions, ae_features)

#             next_state, reward, done, _ = env.step(action)

#             # Extract next AE features
#             next_ae_features = None
#             with torch.no_grad():
#                 try:
#                     next_image_only = torch.FloatTensor(next_state[0:1]).unsqueeze(0).to(DEVICE)
#                     _, next_features, _ = ae(next_image_only)
#                     next_ae_features = next_features.get('final_features', None)
#                     if next_ae_features is not None:
#                         next_ae_features = next_ae_features.squeeze().cpu().numpy()
#                 except Exception:
#                     pass

#             if use_feature_aware:
#                 agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features, feature_guidance)
#             else:
#                 agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features)

#             if global_step % DQN_UPDATE_FREQ == 0 and len(agent.memory) >= agent.batch_size:
#                 loss = agent.replay()
#                 try:
#                     loss_val = loss.item() if hasattr(loss, 'item') else loss
#                     recent_losses.append(loss_val)
#                     losses.append(loss_val)
#                 except Exception:
#                     pass

#             if hasattr(agent, "learning_steps") and agent.learning_steps % agent.target_update_freq == 0 and agent.learning_steps > 0:
#                 agent.update_target_network()

#             state = next_state
#             ep_reward += reward
#             ep_steps += 1
#             global_step += 1

#             # Track best result
#             if reward > 0 and ep_reward > best_reward:
#                 best_reward = ep_reward
#                 best_image = env.current_image.copy()
#                 current_best = best_image.copy()

#             if ep_steps > 2000:
#                 break

#         agent.end_episode()

#         final_metrics = env.get_current_metrics() if hasattr(env, "get_current_metrics") else {}
#         current_image = env.current_image.copy()
        
#         # Calculate average loss for this episode
#         avg_loss = np.mean(recent_losses) if recent_losses else 0.0
        
#         metrics_rows.append({
#             "episode": ep + 1,
#             "reward": float(ep_reward),
#             "steps": int(ep_steps),
#             "psnr": float(final_metrics.get("psnr", 0.0)),
#             "ssim": float(final_metrics.get("ssim", 0.0)),
#             "lpips": float(final_metrics.get("lpips", 0.0) if final_metrics.get("lpips") else 0.0),
#             "epsilon": float(agent.epsilon if hasattr(agent, "epsilon") else 0.0),
#             "loss": float(avg_loss),
#             "remaining_pixels": int(final_metrics.get("remaining_pixels", 0)),
#             "timestamp": datetime.now().isoformat()
#         })

#         rewards_history.append(float(ep_reward))
#         episodes_list.append(ep + 1)

#         if visualize and ((ep % VISUAL_EVERY) == 0 or ep == num_episodes - 1):
#             update_enhanced_visual(
#                 fig, axs, visual_objects, 
#                 orig_display, init_display, current_image, current_best,
#                 episodes_list, losses, rewards_history
#             )
#             save_enhanced_visual_example(orig_display, init_display, current_image, current_best, f"ep{ep+1}", reward_mode)

#         if (ep + 1) % 10 == 0 or ep == 0:
#             recent_avg = np.mean([r["reward"] for r in metrics_rows[-10:]]) if len(metrics_rows) >= 1 else ep_reward
#             recent_loss = np.mean([r["loss"] for r in metrics_rows[-10:]]) if len(metrics_rows) >= 1 else 0.0
#             print(f"[EP {ep+1}/{num_episodes}] reward={ep_reward:.3f} steps={ep_steps} "
#                   f"avg10_reward={recent_avg:.3f} avg10_loss={recent_loss:.3f} eps={agent.epsilon:.3f}")

#         if (ep + 1) % SAVE_EVERY == 0 or ep == num_episodes - 1:
#             save_checkpoint(agent, ep + 1)

#     # Save final metrics
#     df = pd.DataFrame(metrics_rows)
#     df.to_csv(LOG_CSV, index=False)
#     print(f"[INFO] Training complete. Saved metrics to {LOG_CSV}")
    
#     # Print final statistics
#     print(f"\n[INFO] Final Statistics:")
#     print(f"  - Average reward: {df['reward'].mean():.3f}")
#     print(f"  - Average PSNR: {df['psnr'].mean():.3f}")
#     print(f"  - Average SSIM: {df['ssim'].mean():.3f}")
#     print(f"  - Average loss: {df['loss'].mean():.3f}")
#     print(f"  - Final epsilon: {agent.epsilon:.3f}")
    
#     return agent, df

# # -----------------------
# # CLI runner with dataset choice
# # -----------------------
# if __name__ == "__main__":
#     import argparse
    
#     parser = argparse.ArgumentParser(description='Train DQN Agent for Image Inpainting')
#     parser.add_argument('--dataset', type=str, default=DATASET_CHOICE, 
#                        choices=['mnist', 'emnist', 'combined', 'clean_mnist'],
#                        help='Dataset to use for training')
#     parser.add_argument('--feature-aware', action='store_true', default=USE_FEATURE_AWARE,
#                        help='Use feature-aware agent (default: True)')
#     parser.add_argument('--standard', action='store_false', dest='feature_aware',
#                        help='Use standard agent instead of feature-aware')
#     parser.add_argument('--reward', type=str, default=REWARD_MODE,
#                        choices=['psnr_delta', 'ssim_delta', 'lpips_delta', 'hybrid_perceptual', 'hybrid_adaptive'],
#                        help='Reward mode for training')
#     parser.add_argument('--episodes', type=int, default=NUM_EPISODES,
#                        help='Number of training episodes')
    
#     args = parser.parse_args()
    
#     print("=== DQN Agent Training ===")
#     print(f"Device: {DEVICE}")
#     print(f"Dataset choice: {args.dataset}")
#     print(f"Using Feature-Aware Agent: {args.feature_aware}")
#     print(f"Reward mode: {args.reward}")
#     print(f"Num episodes: {args.episodes}")

#     agent, metrics_df = train_agent(
#         num_episodes=args.episodes,
#         dataset_choice=args.dataset,
#         use_feature_aware=args.feature_aware,
#         reward_mode=args.reward
#     )
    
#     print("\nDone. Final metrics snapshot:")
#     print(metrics_df.tail().to_string(index=False))



# ===========================================================================================

# # train_agent.py
# # Train a Feature-Aware Dueling DQN agent for inpainting using a pretrained AutoEncoder.

# import os
# import random
# import numpy as np
# import torch
# import torch.optim as optim
# from torch.utils.data import DataLoader, ConcatDataset, Dataset
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# import pandas as pd
# from datetime import datetime
# from lpips import LPIPS

# # local imports - adjust paths if you put modules elsewhere
# from env import InpaintingEnv
# from networks.autoencoder import AutoEncoder, Discriminator
# from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent

# # -----------------------
# # Config
# # -----------------------
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# MODEL_DIR = "models"
# os.makedirs(MODEL_DIR, exist_ok=True)

# # Agent hyperparams (change as needed)
# NUM_EPISODES = 200
# DQN_UPDATE_FREQ = 4          # how often to call replay (in env steps)
# TARGET_UPDATE_FREQ = 1000    # in agent steps; agent has update_target_network() method
# SAVE_EVERY = 50              # save agent and example visuals every N episodes
# BATCH_SIZE = 32
# ACTION_DIMENSIONS =2 # binary fill actions (0/1 pixel decisions)
# ACTION_SIZE = 28 * 28 * ACTION_DIMENSIONS    # pixels * intensities
# DQN_LR = 3e-5


# # RL training options
# USE_FEATURE_AWARE = True     # True -> FeatureAwareDQNAgent, False -> DQNAgent
# REWARD_MODE = "hybrid_perceptual"  # 'psnr_delta'|'ssim_delta'|'lpips_delta'|'hybrid_perceptual'

# # Dataset choices: "clean" (CSV), "mnist" (torchvision), "combined"
# DATASET_CHOICE = "mnist"
# CLEAN_CSV_PATH = "/home/user/Documents/Project 3P/archive/train.csv"  # only used if DATASET_CHOICE == "clean"

# # Visualization / logging
# VISUALIZE = True
# VISUAL_EVERY = 1   # update visual every episode
# LOG_CSV = os.path.join(MODEL_DIR, f"dqn_training_history_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}.csv")
# CHECKPOINT_PREFIX = os.path.join(MODEL_DIR, f"dqn_agent_{'feature' if USE_FEATURE_AWARE else 'standard'}_{REWARD_MODE}")

# # -----------------------
# # Dataset helpers
# # -----------------------
# class MNISTFromCSV(Dataset):
#     def __init__(self, csv_path, transform=None):
#         import pandas as pd
#         from torchvision import transforms as _T
#         self.data = pd.read_csv(csv_path)
#         self.transform = transform
#         self.labels = self.data.iloc[:, 0].values.astype(np.int64)
#         self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         img = self.images[idx]
#         label = self.labels[idx]
#         img = transforms.functional.to_pil_image(img)
#         if self.transform:
#             img = self.transform(img)
#         return img, label

# def get_loader(dataset_choice=DATASET_CHOICE, batch_size=1, shuffle=True, csv_path=CLEAN_CSV_PATH):
#     transform = transforms.Compose([
#         transforms.ToTensor(),              # [0,1]
#     ])
#     if dataset_choice == "clean":
#         if not os.path.exists(csv_path):
#             raise FileNotFoundError(f"CSV file not found: {csv_path}")
#         ds = MNISTFromCSV(csv_path, transform=transform)
#     elif dataset_choice == "combined":
#         mn = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
#         em = datasets.EMNIST(root="./data", split="digits", train=True, transform=transform, download=True)
#         ds = ConcatDataset([mn, em])
#     else:
#         ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)

#     return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# # -----------------------
# # Visual helpers
# # -----------------------
# def init_visual():
#     plt.ion()
#     fig, axs = plt.subplots(1, 3, figsize=(9, 3))
#     ims = [axs[i].imshow(np.zeros((28,28)), cmap="gray", vmin=0, vmax=1) for i in range(3)]
#     for ax in axs:
#         ax.axis('off')
#     axs[0].set_title("Original")
#     axs[1].set_title("Masked")
#     axs[2].set_title("Result")
#     fig.canvas.draw()
#     fig.canvas.flush_events()
#     return fig, axs, ims

# def update_visual(fig, axs, ims, orig, masked, result):
#     ims[0].set_data(orig)
#     ims[1].set_data(masked)
#     ims[2].set_data(result)
#     fig.canvas.draw()
#     fig.canvas.flush_events()

# # -----------------------
# # Load / prepare models
# # -----------------------
# def load_or_warn_autoencoder():
#     ae_path = os.path.join(MODEL_DIR, "autoencoder_final.pth")
#     disc_path = os.path.join(MODEL_DIR, "discriminator_final.pth")
#     ae = None; disc = None
#     if os.path.exists(ae_path):
#         ae = AutoEncoder().to(DEVICE)
#         ae.load_state_dict(torch.load(ae_path, map_location=DEVICE))
#         ae.eval()
#         print("[INFO] Loaded AutoEncoder:", ae_path)
#     else:
#         print("[WARN] AutoEncoder checkpoint not found at", ae_path)

#     if os.path.exists(disc_path):
#         disc = Discriminator().to(DEVICE)
#         disc.load_state_dict(torch.load(disc_path, map_location=DEVICE))
#         disc.eval()
#         print("[INFO] Loaded Discriminator:", disc_path)
#     else:
#         print("[WARN] Discriminator checkpoint not found at", disc_path)

#     return ae, disc

# # -----------------------
# # Save functions
# # -----------------------
# def save_checkpoint(agent, episode):
#     path = f"{CHECKPOINT_PREFIX}_ep{episode}.pth"
#     agent.save(path)
#     print(f"[INFO] Saved agent checkpoint to {path}")

# def save_visual_example(orig, masked, result, tag):
#     out = os.path.join(MODEL_DIR, f"dqn_example_{tag}.png")
#     plt.figure(figsize=(6,2))
#     plt.subplot(1,3,1); plt.imshow(orig, cmap='gray'); plt.title("Original"); plt.axis('off')
#     plt.subplot(1,3,2); plt.imshow(masked, cmap='gray'); plt.title("Masked"); plt.axis('off')
#     plt.subplot(1,3,3); plt.imshow(result, cmap='gray'); plt.title("Result"); plt.axis('off')
#     # More subplots for the current and also losses and rewards.....
#     plt.tight_layout()
#     plt.savefig(out, dpi=150)
#     plt.close()
#     print(f"[INFO] Saved example visualization to {out}")

# # -----------------------
# # Training loop
# # -----------------------
# def train_agent(
#     num_episodes=NUM_EPISODES,
#     dataset_choice=DATASET_CHOICE,
#     use_feature_aware=USE_FEATURE_AWARE,
#     reward_mode=REWARD_MODE,
#     visualize=VISUALIZE
# ):
#     # Load AE + Discriminator
#     ae, disc = load_or_warn_autoencoder()

#     # If AE is missing, abort (you wanted AE guidance). You can set ae=None to train blind agent.
#     if ae is None:
#         raise RuntimeError("AutoEncoder must be trained and available at models/autoencoder_final.pth before RL training.")

#     # LPIPS metric for env
#     try:
#         lpips_metric = LPIPS(net='vgg').to(DEVICE).eval()
#     except Exception:
#         lpips_metric = None
#         print("[WARN] LPIPS unavailable; perceptual reward will use MSE proxy.")

#     # Agent
#     if use_feature_aware:
#         agent = FeatureAwareDQNAgent(action_size=ACTION_SIZE, ae=ae, learning_rate=DQN_LR, device=DEVICE)
#     else:
#         agent = DQNAgent(action_size=ACTION_SIZE, ae=ae, learning_rate=DQN_LR, device=DEVICE)

#     # If agent has target update freq setting, override or use provided
#     agent.target_update_freq = TARGET_UPDATE_FREQ

#     # Data loader for episodes
#     data_loader = get_loader(dataset_choice, batch_size=1, shuffle=True)
#     data_iter = iter(data_loader)

#     # Visual setup
#     if visualize:
#         fig, axs, ims = init_visual()
#     else:
#         fig = axs = ims = None

#     # Logs
#     metrics_rows = []
#     losses = []
#     best_reward = -1e9
#     global_step = 0

#     for ep in range(num_episodes):
#         # get image
#         try:
#             img_t, _ = next(data_iter)
#         except StopIteration:
#             data_iter = iter(data_loader)
#             img_t, _ = next(data_iter)

#         # Convert to numpy 28x28 in [0,1]
#         img_np = img_t.squeeze().numpy().astype(np.float32)

#         # Create environment with random mask size for diversity
#         mh = random.randint(8, 14)
#         mw = random.randint(8, 14)
#         env = InpaintingEnv(img_np, ae=ae, discriminator=disc,
#                             mask_size=(mh, mw), device=DEVICE,
#                             reward_mode=reward_mode, use_feature_guidance=use_feature_aware)
#         if lpips_metric is not None:
#             env.lpips = lpips_metric

#         agent.set_high_intensity_pixels(env.high_intensity_pixels)

#         # Episode start
#         state = env.reset()
#         done = False
#         ep_reward = 0.0
#         ep_steps = 0
#         recent_losses = []

#         # store visuals for this episode
#         orig_display = env.original.copy()
#         masked_display = env.current_image.copy()

#         while not done:
#             # Prepare AE features and guidance
#             ae_features = None
#             with torch.no_grad():
#                 # Prepare state tensor for AE: state is numpy (C,H,W)
#                 st_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
#                 # AE forward expects [B, C, H, W] where C can be 1 or 2 depending on how AE was trained.
#                 # Our AutoEncoder expects single-channel input by default; if AE expects two channels, you may need to send masked+mask.
#                 try:
#                     recon, features, _ = ae(st_t)
#                     if 'final_features' in features:
#                         ae_features = features['final_features'].squeeze().cpu().numpy()
#                 except Exception:
#                     # fallback: try providing only image channel
#                     try:
#                         image_only = st_t[:, :1, :, :]
#                         recon, features, _ = ae(image_only)
#                         if 'final_features' in features:
#                             ae_features = features['final_features'].squeeze().cpu().numpy()
#                     except Exception:
#                         ae_features = None

#             # Feature guidance for env (env handles AE internally, but we also get it for agent use)
#             feature_guidance = None
#             if use_feature_aware:
#                 try:
#                     # env.get_feature_guidance expects optionally a state_tensor
#                     feature_guidance = env.get_feature_guidance(state_tensor=torch.FloatTensor(state).unsqueeze(0).to(DEVICE))
#                 except Exception:
#                     feature_guidance = None

#             # Available actions
#             available_actions = env.get_available_actions()
#             if len(available_actions) == 0:
#                 break

#             # Agent chooses action
#             action = agent.act(state, available_actions, ae_features, feature_guidance) if use_feature_aware else agent.act(state, available_actions, ae_features)

#             # Step env
#             next_state, reward, done, info = env.step(action)

#             # AE features for next
#             next_ae_features = None
#             with torch.no_grad():
#                 try:
#                     ns_t = torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)
#                     _, next_features, _ = ae(ns_t)
#                     if 'final_features' in next_features:
#                         next_ae_features = next_features['final_features'].squeeze().cpu().numpy()
#                 except Exception:
#                     next_ae_features = None

#             # store experience
#             if use_feature_aware:
#                 agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features, feature_guidance)
#             else:
#                 agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features)

#             # periodic learning
#             if global_step % DQN_UPDATE_FREQ == 0 and len(agent.memory) >= agent.batch_size:
#                 loss = agent.replay()
#                 try:
#                     recent_losses.append(loss if isinstance(loss, float) else loss.item())
#                     losses.append(recent_losses[-1])
#                 except Exception:
#                     pass

#             # target update handled internally by agent if it uses learning_steps, else do periodic copy
#             if hasattr(agent, "learning_steps") and agent.learning_steps % agent.target_update_freq == 0 and agent.learning_steps > 0:
#                 agent.update_target_network()

#             # update counters
#             state = next_state
#             ep_reward += reward
#             ep_steps += 1
#             global_step += 1

#             # safety cap to avoid very long episodes
#             if ep_steps > 2000:
#                 break

#         # end episode
#         agent.end_episode()

#         # compute final image metrics for this episode
#         final_metrics = env.get_current_metrics() if hasattr(env, "get_current_metrics") else {}
#         row = {
#             "episode": ep + 1,
#             "reward": float(ep_reward),
#             "steps": int(ep_steps),
#             "psnr": float(final_metrics.get("psnr", 0.0)),
#             "ssim": float(final_metrics.get("ssim", 0.0)),
#             "lpips": float(final_metrics.get("lpips", 0.0) if final_metrics.get("lpips") is not None else 0.0),
#             "epsilon": float(agent.epsilon if hasattr(agent, "epsilon") else 0.0),
#             "timestamp": datetime.now().isoformat()
#         }
#         metrics_rows.append(row)

#         # visualization and example saving
#         if visualize and ((ep % VISUAL_EVERY) == 0 or ep == num_episodes - 1):
#             current_result = env.current_image.copy()
#             update_visual(fig, axs, ims, orig_display, masked_display, current_result)
#             # save a small example image file
#             save_visual_example(orig_display, masked_display, current_result, f"ep{ep+1}")

#         # print progress
#         if (ep + 1) % 10 == 0 or ep == 0:
#             recent_avg = np.mean([r["reward"] for r in metrics_rows[-10:]]) if len(metrics_rows) >= 1 else ep_reward
#             print(f"[EP {ep+1}/{num_episodes}] reward={ep_reward:.3f} steps={ep_steps} avg10={recent_avg:.3f} eps={agent.epsilon:.3f}")

#         # save checkpoint periodically
#         if (ep + 1) % SAVE_EVERY == 0 or ep == num_episodes - 1:
#             save_checkpoint(agent, ep + 1)

#     # Save metrics CSV
#     df = pd.DataFrame(metrics_rows)
#     df.to_csv(LOG_CSV, index=False)
#     print(f"[INFO] Training complete. Saved metrics to {LOG_CSV}")
#     return agent, df

# # -----------------------
# # CLI runner
# # -----------------------
# if __name__ == "__main__":
#     print("=== DQN Agent Training ===")
#     print(f"Device: {DEVICE}")
#     print(f"Dataset choice: {DATASET_CHOICE}")
#     print(f"Using Feature-Aware Agent: {USE_FEATURE_AWARE}")
#     print(f"Reward mode: {REWARD_MODE}")
#     print(f"Num episodes: {NUM_EPISODES}")

#     agent, metrics_df = train_agent(
#         num_episodes=NUM_EPISODES,
#         dataset_choice=DATASET_CHOICE,
#         use_feature_aware=USE_FEATURE_AWARE,
#         reward_mode=REWARD_MODE,
#         visualize=VISUALIZE
#     )

#     print("Done. Final metrics snapshot:")
#     print(metrics_df.tail().to_string(index=False))
