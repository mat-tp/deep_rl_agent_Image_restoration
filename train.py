# train.py (PART 1 of 2)
import os
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import deque
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from lpips import LPIPS

# Local imports (your repo structure)
from env import InpaintingEnv
from networks.autoencoder import AutoEncoder, Discriminator
from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent

# ------------------------
# Configurable parameters
# ------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# AutoEncoder training hyperparams
AE_LR = 1e-4
AE_BATCH = 32
AE_EPOCHS = 5  # set low for quick checks; increase when running real training

# DQN training hyperparams
DQN_LR = 1e-4
DQN_EPISODES = 200  # per config (you can change in main)
DQN_SAVE_FREQ = 50
DQN_UPDATE_FREQ = 4

# Visualization settings
RECENT_WINDOW = 30  # used for smoothing reward / loss display
VISUALIZE_EVERY_N_EPISODES = 1  # update visual grid every episode (tune as required)

# ------------------------
# Data loader helpers
# ------------------------

# READING A CSV FILE : In the new change I want to shift from training on standard mnist dataset and Now I want to use cleaned one 
# Torch vision way of loading images ;

# import torch
# from torch.utils.data import Dataset, DataLoader
# import pandas as pd
# import numpy as np
# from torchvision import transforms

# class MNISTFromCSV(Dataset):
#     def __init__(self, csv_path, transform=None):
#         self.data = pd.read_csv(csv_path)
#         self.transform = transform

#         self.labels = self.data.iloc[:, 0].values.astype(np.int64)
#         self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)  # Shape: (N, 28, 28)

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         image = self.images[idx]
#         label = self.labels[idx]

#         # Convert to PIL Image for transforms (ToTensor expects PIL or numpy)
#         image = transforms.functional.to_pil_image(image)

#         if self.transform:
#             image = self.transform(image)

#         return image, label

# def get_mnist_dataloader(csv_path, batch_size=64,train=True, shuffle=True):
#     transform = transforms.Compose([
#         transforms.ToTensor(),  # Converts to [0,1]
#         transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
#     ])

#     dataset = MNISTFromCSV(csv_path, transform=transform)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

# train_loader = get_mnist_dataloader('/home/user/Documents/Project 3P/archive/train.csv', batch_size=64)

# # Iterate through one batch
# images, labels = next(iter(train_loader))
# print(images.shape)  # Should be [64, 1, 28, 28]
# print(labels[:10])




# ==========================

def get_mnist_dataloader(batch_size=AE_BATCH, train=True, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def get_emnist_dataloader(batch_size=AE_BATCH, train=True, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.EMNIST(root='./data', split='digits', train=train, download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def get_combined_dataloader(batch_size=AE_BATCH, train=True, shuffle=True):
    mn = datasets.MNIST(root='./data', train=train, download=True, transform=transforms.ToTensor())
    em = datasets.EMNIST(root='./data', split='digits', train=train, download=True, transform=transforms.ToTensor())
    combined = ConcatDataset([mn, em])
    return DataLoader(combined, batch_size=batch_size, shuffle=shuffle)

# ------------------------
# Utility helpers
# ------------------------
def create_masked_inputs(images, mask_size_range=(6, 12)):
    """Create masked inputs for autoencoder training."""
    batch_size, _, height, width = images.shape
    masks = torch.ones_like(images)
    masked_images = images.clone()
    for i in range(batch_size):
        mh = random.randint(mask_size_range[0], mask_size_range[1])
        mw = random.randint(mask_size_range[0], mask_size_range[1])
        sr = random.randint(0, height - mh)
        sc = random.randint(0, width - mw)
        masks[i, :, sr:sr+mh, sc:sc+mw] = 0.0
        masked_images[i, :, sr:sr+mh, sc:sc+mw] = 0.0
    return masked_images, masks

# New masking that combines scattered and mixed
def create_masked_inputs(images, mask_type='mixed', mask_size_range=(6, 12), scatter_fraction=0.05):
    """
    Create masked inputs for autoencoder training with flexible masking styles.
    
    mask_type: 'rectangular', 'scattered', or 'mixed'
    scatter_fraction: fraction of pixels to randomly zero out for scattered masks
    """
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

def save_csv_history(history: dict, filename: str):
    df = pd.DataFrame(history)
    df.to_csv(filename, index=False)
    print(f"[INFO] Saved history to {filename}")

# ------------------------
# AutoEncoder training
# ------------------------
def train_autoencoder(num_epochs=AE_EPOCHS, batch_size=AE_BATCH):
    """
    Pre-train the AutoEncoder (Context-Encoder style) with a Discriminator.
    Saves models to models/ if training completes.
    """
    print("[AE] Starting AutoEncoder training...")
    # csv_path = '/home/user/Documents/Project 3P/archive/train.csv'
    device = DEVICE
    ae = AutoEncoder().to(device)
    disc = Discriminator().to(device)
    ae_opt = optim.Adam(ae.parameters(), lr=AE_LR)
    disc_opt = optim.Adam(disc.parameters(), lr=AE_LR)

    train_loader = get_mnist_dataloader(batch_size=batch_size, train=True, shuffle=True)

    history = {
        'epoch': [], 'ae_loss': [], 'disc_loss': [], 'recon_loss': [], 'adv_loss': [], 'perc_loss': [], 'timestamp': []
    }

    for epoch in range(num_epochs):
        ae.train()
        disc.train()
        epoch_ae_loss = 0.0
        epoch_disc_loss = 0.0
        epoch_recon = 0.0
        epoch_adv = 0.0
        epoch_perc = 0.0

        loop = tqdm(train_loader, desc=f"AE Epoch {epoch+1}/{num_epochs}")
        for images, _ in loop:
            images = images.to(device)  # [B,1,28,28], normalized 0..1 or -1..1 depending on transform
            # create mask; we expect AE input to have 2 channels: masked_image, mask
            masked_imgs, masks = create_masked_inputs(images, mask_size_range=(6, 12))
            ae_input = torch.cat([masked_imgs, masks], dim=1)  # [B,2,28,28]

            batch_size_local = images.size(0)
            real_labels = torch.ones(batch_size_local, 1, 1, 1).to(device)
            fake_labels = torch.zeros(batch_size_local, 1, 1, 1).to(device)

            # --- Train Discriminator ---
            disc_opt.zero_grad()
            real_out = disc(images)
            real_loss = torch.nn.functional.binary_cross_entropy(real_out, real_labels)
            with torch.no_grad():
                fake_recon, _, _ = ae(ae_input)
            fake_out = disc(fake_recon.detach())
            fake_loss = torch.nn.functional.binary_cross_entropy(fake_out, fake_labels)
            disc_loss = (real_loss + fake_loss) * 0.5
            disc_loss.backward()
            disc_opt.step()

            # --- Train AE ---
            ae_opt.zero_grad()
            recon, _, _ = ae(ae_input)
            ae_loss, loss_components = ae.get_joint_loss(recon, images, disc, real_labels)
            ae_loss.backward()
            ae_opt.step()

            epoch_ae_loss += loss_components['total']
            epoch_disc_loss += disc_loss.item()
            epoch_recon += loss_components['reconstruction']
            epoch_adv += loss_components['adversarial'] if loss_components['adversarial'] else 0.0
            epoch_perc += loss_components['perceptual']

            loop.set_postfix({
                'AE_total': f"{loss_components['total']:.4f}",
                'Disc': f"{disc_loss.item():.4f}",
                'Recon': f"{loss_components['reconstruction']:.4f}"
            })

        # average metrics
        n_batches = len(train_loader)
        history['epoch'].append(epoch + 1)
        history['ae_loss'].append(epoch_ae_loss / n_batches)
        history['disc_loss'].append(epoch_disc_loss / n_batches)
        history['recon_loss'].append(epoch_recon / n_batches)
        history['adv_loss'].append(epoch_adv / n_batches)
        history['perc_loss'].append(epoch_perc / n_batches)
        history['timestamp'].append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"[AE] Epoch {epoch+1}/{num_epochs} summary: AE_total={history['ae_loss'][-1]:.4f}, Disc={history['disc_loss'][-1]:.4f}")

        # optionally save partial checkpoints
        if (epoch + 1) % 10 == 0:
            torch.save(ae.state_dict(), os.path.join(MODEL_DIR, f"autoencoder_epoch_{epoch+1}.pth"))
            torch.save(disc.state_dict(), os.path.join(MODEL_DIR, f"discriminator_epoch_{epoch+1}.pth"))

    # final save
    torch.save(ae.state_dict(), os.path.join(MODEL_DIR, "autoencoder_final.pth"))
    torch.save(disc.state_dict(), os.path.join(MODEL_DIR, "discriminator_final.pth"))
    save_csv_history(history, os.path.join(MODEL_DIR, "ae_training_history.csv"))

    # plot AE training metrics
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 3, 1); plt.plot(history['ae_loss']); plt.title("AE Total Loss"); plt.grid(True)
    plt.subplot(2, 3, 2); plt.plot(history['disc_loss']); plt.title("Discriminator Loss"); plt.grid(True)
    plt.subplot(2, 3, 3); plt.plot(history['recon_loss']); plt.title("Reconstruction Loss"); plt.grid(True)
    plt.subplot(2, 3, 4); plt.plot(history['adv_loss']); plt.title("Adversarial Loss"); plt.grid(True)
    plt.subplot(2, 3, 5); plt.plot(history['perc_loss']); plt.title("Perceptual Loss"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "ae_training_losses.png"), dpi=150, bbox_inches='tight')
    plt.close()

    print("[AE] AutoEncoder training completed and saved.")
    return ae, disc

# train.py (PART 2 of 2)
# Continue from PART 1 (imports and AE training above)

# ------------------------
# Visualization utilities
# ------------------------
def init_visual_grid():
    """
    Creates the 2x3 figure and returns handles for updating.
    Layout:
      [Original | Initial | Current]
      [Best     | Loss    | Reward ]
    """
    plt.ion()
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))

    # Top row: images
    orig_im = axs[0, 0].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    axs[0, 0].set_title("Original"); axs[0, 0].axis('off')

    init_im = axs[0, 1].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    axs[0, 1].set_title("Initial (masked)"); axs[0, 1].axis('off')

    curr_im = axs[0, 2].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    axs[0, 2].set_title("Current"); axs[0, 2].axis('off')

    # Bottom row: best + loss + reward
    best_im = axs[1, 0].imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    axs[1, 0].set_title("Best (by reward)"); axs[1, 0].axis('off')

    loss_ax = axs[1, 1]
    loss_line, = loss_ax.plot([], [], 'b-')
    loss_ax.set_title("Loss"); loss_ax.set_xlabel("Episode"); loss_ax.set_ylabel("Loss")
    loss_ax.grid(True)

    reward_ax = axs[1, 2]
    reward_line, = reward_ax.plot([], [], 'r-')
    reward_ax.set_title("Reward"); reward_ax.set_xlabel("Episode"); reward_ax.set_ylabel("Reward")
    reward_ax.grid(True)

    plt.tight_layout(pad=2.0)
    fig.canvas.draw()
    fig.canvas.flush_events()

    handles = {
        'fig': fig, 'axs': axs,
        'orig_im': orig_im, 'init_im': init_im, 'curr_im': curr_im, 'best_im': best_im,
        'loss_ax': loss_ax, 'loss_line': loss_line,
        'reward_ax': reward_ax, 'reward_line': reward_line
    }
    return handles

def update_visual_grid(handles, orig, init, curr, best, loss_list, reward_list):
    """
    Update the images and the loss/reward plots in existing grid.
    orig, init, curr, best: numpy arrays (28x28)
    loss_list, reward_list: lists of floats (per episode)
    """
    # images
    handles['orig_im'].set_data(orig)
    handles['init_im'].set_data(init)
    handles['curr_im'].set_data(curr)
    handles['best_im'].set_data(best)

    # loss plot
    if len(loss_list) > 0:
        handles['loss_line'].set_data(range(len(loss_list)), loss_list)
        handles['loss_ax'].relim(); handles['loss_ax'].autoscale_view()

    # reward plot
    if len(reward_list) > 0:
        handles['reward_line'].set_data(range(len(reward_list)), reward_list)
        handles['reward_ax'].relim(); handles['reward_ax'].autoscale_view()

    handles['fig'].canvas.draw()
    handles['fig'].canvas.flush_events()

# ------------------------
# Core DQN training (single agent config)
# ------------------------
def train_dqn_agent(
    autoencoder=None,
    discriminator=None,
    reward_mode="hybrid_perceptual",
    num_episodes=DQN_EPISODES,
    use_feature_aware=True,
    visualize=True,
    dataset_loader_fn=get_mnist_dataloader
):
    """
    Train either FeatureAwareDQNAgent or Standard DQNAgent depending on use_feature_aware.
    Visualizes training across dataset items using the 2x3 grid.
    """
    device = DEVICE
    action_size = 784 * 4

    lpips_metric = LPIPS(net='vgg').to(device).eval()

    # Create agent
    if use_feature_aware:
        agent = FeatureAwareDQNAgent(action_size=action_size, ae=autoencoder, learning_rate=DQN_LR, device=device)
    else:
        agent = DQNAgent(action_size=action_size, ae=autoencoder, learning_rate=DQN_LR, device=device)

    # training history containers
    training_history = {
        'episode_rewards': [], 'episode_lengths': [], 'exploration_rates': [],
        'loss_history': [], 'episode_metrics': []
    }
    if use_feature_aware:
        training_history['feature_utilization'] = []

    # visualization init
    viz_handles = init_visual_grid() if visualize else None
    ep_losses = []
    ep_rewards = []

    # We'll iterate through episodes, each episode picks a random image from loader
    data_loader = dataset_loader_fn(batch_size=1, train=True, shuffle=True)
    data_iter = iter(data_loader)

    best_overall_reward = -1e9
    best_state_for_display = None

    for episode in range(num_episodes):
        # get next image (rotate loader iterator)
        try:
            image_tensor, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            image_tensor, _ = next(data_iter)

        # convert to numpy 28x28 (un-normalize if necessary)
        img = image_tensor.squeeze().numpy()
        # convert range: if normalized in dataset, bring to [0,1] by (img*0.5 + 0.5) if needed.
        # The dataset used earlier normalized to 0..1 via ToTensor. Our env expects 0..1 or 0..255 converted inside.
        if img.max() <= 1.0 and img.min() >= -1.0:
            # If original used Normalize((0.5,), (0.5,)), then ToTensor gives [0,1], but earlier we used Normalize in AE.
            # For safety, assume img is in [0,1]
            pass

        image_np = (img * 1.0).astype(np.float32)  # ensure float32

        # Random mask size per episode for diversity
        mh = random.randint(8, 16)
        mw = random.randint(8, 16)
        env = InpaintingEnv(image_np, ae=autoencoder, discriminator=discriminator,
                            mask_size=(mh, mw), device=device, reward_mode=reward_mode, use_feature_guidance=use_feature_aware)

        env.lpips = lpips_metric
        
        # Set agent high-intensity pixels if available
        agent.set_high_intensity_pixels(env.high_intensity_pixels)

        state = env.reset()  # returns numpy state (channels, H, W)
        total_reward = 0.0
        steps = 0
        done = False

        recent_losses = deque(maxlen=RECENT_WINDOW)
        recent_rewards = deque(maxlen=RECENT_WINDOW)

        # store initial & original & best for display
        original_display = env.original.copy()
        initial_display = env.current_image.copy()
        best_display = env.current_image.copy()
        best_reward_for_this_image = -1e9

        # episode loop
        while not done:
            # Prepare tensors for AE and agent
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)  # [1,C,H,W]

            # Get AE features if needed
            ae_features = None
            if autoencoder is not None:
                with torch.no_grad():
                    recon, ae_features_tensor, _ = autoencoder(state_tensor)
                    # ae_features_tensor is [B, 256] per your AE; make numpy for agent storage where needed
                    ae_features = ae_features_tensor.squeeze().cpu().numpy() if (ae_features_tensor is not None) else None

            # Feature guidance: call env.get_feature_guidance(state_tensor)
            feature_guidance = None
            if autoencoder is not None and use_feature_aware:
                feature_guidance = env.get_feature_guidance(state_tensor=state_tensor)

            # available actions
            available_actions = env.get_available_actions()
            if len(available_actions) == 0:
                # nothing to do: break
                break

            # choose action
            if use_feature_aware:
                action = agent.act(state, available_actions, ae_features, feature_guidance)
            else:
                action = agent.act(state, available_actions, ae_features)


            # step
            next_state, reward, done, info = env.step(action)

            # next ae features for replay
            next_ae_features = None
            if autoencoder is not None:
                with torch.no_grad():
                    next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                    _, next_ae_features_tensor, _ = autoencoder(next_state_tensor)
                    next_ae_features = next_ae_features_tensor.squeeze().cpu().numpy() if (next_ae_features_tensor is not None) else None

            # store and train
            if use_feature_aware:
                agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features, feature_guidance)
            else:
                agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features)


            if steps % DQN_UPDATE_FREQ == 0 and len(agent.memory) >= agent.batch_size:
                loss = agent.replay()
                recent_losses.append(loss if isinstance(loss, float) else (loss.item() if hasattr(loss, 'item') else 0.0))
                ep_losses.append(recent_losses[-1])
                training_history['loss_history'].append(recent_losses[-1])

            # update counters
            state = next_state
            steps += 1
            total_reward += reward
            recent_rewards.append(reward)

            # update best display if improved
            if total_reward > best_reward_for_this_image:
                best_reward_for_this_image = total_reward
                best_display = env.current_image.copy()

            # visualization per step is too noisy; we update at the end of episode (or per x steps)
            # to avoid blocking, you may show per-episode or every N steps.

        # end of episode
        agent.end_episode()
        current_metrics = env.get_current_metrics()
        training_history['episode_metrics'].append({
            'episode': episode, 'psnr': current_metrics['psnr'], 'ssim': current_metrics['ssim'],
            'lpips': current_metrics['lpips'], 'total_reward': total_reward, 'steps': steps
        })

        training_history['episode_rewards'].append(total_reward)
        training_history['episode_lengths'].append(steps)
        training_history['exploration_rates'].append(agent.epsilon)
        if use_feature_aware:
            # we attempt to compute feature utilization: fallback 0 if not present
            try:
                # get guidance map and count how many filled pixels inside guidance topk
                g = env.get_feature_guidance()
                if g and 'feature_guidance_map' in g:
                    # guidance_map may be [1,1,28,28] tensor
                    fgmap = g['feature_guidance_map']
                    if isinstance(fgmap, torch.Tensor):
                        fg_flat = fgmap.detach().cpu().numpy().squeeze()
                    else:
                        fg_flat = np.array(fgmap).squeeze()
                    # measure overlap: count filled pixels that were in top 30% guidance area
                    threshold = np.percentile(fg_flat, 70)
                    filled_pixels = np.where(env.mask.flatten() == 1)[0]
                    # convert filled to row/col
                    count = 0
                    for p in filled_pixels:
                        r, c = divmod(p, 28)
                        if fg_flat[r, c] > threshold:
                            count += 1
                    utilization = count / (filled_pixels.size + 1e-8)
                else:
                    utilization = 0.0
            except Exception:
                utilization = 0.0
            training_history['feature_utilization'].append(utilization)

        # append loss & reward for visual curves
        ep_rewards.append(total_reward)
        if len(ep_losses) > 0:
            # average loss for episode if present
            ep_loss_mean = np.mean(ep_losses[-max(1, len(recent_losses)):]) if len(recent_losses) > 0 else 0.0
            ep_losses.append(ep_loss_mean)
        else:
            ep_losses.append(0.0)

        # update best overall
        if total_reward > best_overall_reward:
            best_overall_reward = total_reward
            best_state_for_display = best_display.copy()

        # Visualization update per episode (or according to VISUALIZE_EVERY_N_EPISODES)
        if visualize and ((episode % VISUALIZE_EVERY_N_EPISODES) == 0 or episode == num_episodes - 1):
            update_visual_grid(viz_handles,
                               orig=original_display,
                               init=initial_display,
                               curr=env.current_image.copy(),
                               best=best_state_for_display if best_state_for_display is not None else best_display,
                               loss_list=ep_losses,
                               reward_list=ep_rewards)

        # periodic prints + save
        if (episode + 1) % 10 == 0 or episode == 0:
            avg_last10 = np.mean(training_history['episode_rewards'][-10:]) if len(training_history['episode_rewards']) >= 10 else total_reward
            print(f"[{('FeatureAware' if use_feature_aware else 'Standard')}] Episode {episode+1}/{num_episodes}: Reward={total_reward:.3f}, Steps={steps}, AvgLast10={avg_last10:.3f}, Epsilon={agent.epsilon:.4f}")
        if (episode + 1) % DQN_SAVE_FREQ == 0:
            agent.save(os.path.join(MODEL_DIR, f"dqn_agent_{'feature' if use_feature_aware else 'standard'}_{reward_mode}_ep{episode+1}.pth"))
            print(f"[INFO] Saved agent checkpoint at episode {episode+1}")

    # final save
    agent.save(os.path.join(MODEL_DIR, f"dqn_agent_{'feature' if use_feature_aware else 'standard'}_{reward_mode}_final.pth"))
    # save history CSV & plots
    save_dqn_history_and_plots(training_history, reward_mode, 'FeatureAware' if use_feature_aware else 'Standard')
    return agent, training_history

# ------------------------
# Save & plotting helpers for DQN histories
# ------------------------
def save_dqn_history_and_plots(history, reward_mode, agent_type_tag):
    # CSV history
    csv_path = os.path.join(MODEL_DIR, f"dqn_training_history_{agent_type_tag}_{reward_mode}.csv")
    # flatten episode_metrics
    if 'episode_metrics' in history and history['episode_metrics']:
        df = pd.DataFrame(history['episode_metrics'])
        df['agent_type'] = agent_type_tag
        df['reward_mode'] = reward_mode
        df.to_csv(csv_path, index=False)
        print(f"[INFO] Saved DQN episode metrics to {csv_path}")

    # general stats
    stats_path = os.path.join(MODEL_DIR, f"dqn_training_stats_{agent_type_tag}_{reward_mode}.png")
    # create plots similar to earlier script
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(history['episode_rewards'])
    plt.title(f'Episode Rewards ({agent_type_tag}, {reward_mode})'); plt.grid(True)
    plt.subplot(2, 2, 2)
    plt.plot(history['episode_lengths'])
    plt.title('Episode Lengths'); plt.grid(True)
    plt.subplot(2, 2, 3)
    plt.plot(history['exploration_rates'])
    plt.title('Epsilon'); plt.yscale('log'); plt.grid(True)
    if history['loss_history']:
        plt.subplot(2, 2, 4)
        plt.plot(history['loss_history'])
        plt.title('Loss History'); plt.grid(True)
    plt.tight_layout()
    plt.savefig(stats_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved DQN training stats to {stats_path}")

# ------------------------
# Main driver (runs AE training if missing, then DQN experiments)
# ------------------------
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = DEVICE
    print(f"[MAIN] Using device: {device}")

    # Load or train AE
    autoencoder_path = os.path.join(MODEL_DIR, "autoencoder_final.pth")
    discriminator_path = os.path.join(MODEL_DIR, "discriminator_final.pth")
    autoencoder = None
    discriminator = None
    if os.path.exists(autoencoder_path) and os.path.exists(discriminator_path):
        try:
            autoencoder = AutoEncoder().to(device)
            autoencoder.load_state_dict(torch.load(autoencoder_path, map_location=device))
            autoencoder.eval()
            discriminator = Discriminator().to(device)
            discriminator.load_state_dict(torch.load(discriminator_path, map_location=device))
            discriminator.eval()
            print("[MAIN] Loaded pre-trained AutoEncoder & Discriminator.")
        except Exception as e:
            print(f"[MAIN] Failed to load AE models ({e}), retraining AE from scratch.")
            autoencoder, discriminator = train_autoencoder(num_epochs=AE_EPOCHS)
    else:
        autoencoder, discriminator = train_autoencoder(num_epochs=AE_EPOCHS)

    # Reward modes and agent configurations
    reward_modes = ['psnr_delta', 'ssim_delta', 'lpips_delta', 'hybrid_perceptual']
    agent_configs = [
        {'name': 'standard', 'use_feature_aware': False},
        {'name': 'feature_aware', 'use_feature_aware': True}
    ]

    # Run experiments
    results = {}
    for cfg in agent_configs:
        for mode in reward_modes:
            print(f"\n=== Training {cfg['name']} agent with reward_mode={mode} ===")
            agent, history = train_dqn_agent(
                autoencoder=autoencoder,
                discriminator=discriminator,
                reward_mode=mode,
                num_episodes=DQN_EPISODES,
                use_feature_aware=cfg['use_feature_aware'],
                visualize=True,
                dataset_loader_fn=get_mnist_dataloader  # or get_combined_dataloader
            )
            key = f"{cfg['name']}_{mode}"
            results[key] = {'agent': agent, 'history': history}
            print(f"[MAIN] Completed training for {key}")

    # Create a brief CSV summary of final metrics for each run
    summary_rows = []
    for k, v in results.items():
        hist = v['history']
        if hist['episode_metrics']:
            last = hist['episode_metrics'][-1]
            summary_rows.append({
                'run': k,
                'final_psnr': last['psnr'],
                'final_ssim': last['ssim'],
                'final_lpips': last['lpips'],
                'avg_reward_last_10': np.mean(hist['episode_rewards'][-10:]) if len(hist['episode_rewards']) >= 10 else np.mean(hist['episode_rewards']),
                'episodes': len(hist['episode_rewards']),
                'final_epsilon': hist['exploration_rates'][-1] if hist['exploration_rates'] else 0.0
            })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_csv = os.path.join(MODEL_DIR, "training_summary.csv")
        summary_df.to_csv(summary_csv, index=False)
        print(f"[MAIN] Saved training summary to {summary_csv}")
        print(summary_df.to_string(index=False))

    print("[MAIN] All experiments finished.")

if __name__ == "__main__":
    main()
