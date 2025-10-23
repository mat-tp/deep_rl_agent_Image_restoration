# train_all.py
import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import pandas as pd
from datetime import datetime

import torchvision.datasets as datasets
import torchvision.transforms as transforms

# IMPORT YOUR ENV & NETWORKS
# Make sure this points to your modified environment file that contains Pixel-RL reward modes
from env import InpaintingEnv
from networks.autoencoder import AutoEncoder, Discriminator
from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent


# -------------------------
# Dataset / Utilities
# -------------------------
def get_mnist_dataloader(batch_size=32, train=True, shuffle=True):
    """Get MNIST dataloader with proper normalization (kept as before)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_emnist_dataloader(batch_size=32, train=True, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.EMNIST(root='./data', split='digits', train=train, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_combined_dataloader(batch_size=32, train=True, shuffle=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    mnist_dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    emnist_dataset = datasets.EMNIST(root='./data', split='digits', train=train, download=True, transform=transform)
    combined_dataset = ConcatDataset([mnist_dataset, emnist_dataset])
    print(f"Using combined MNIST + EMNIST dataset ({len(combined_dataset)} samples)")
    return DataLoader(combined_dataset, batch_size=batch_size, shuffle=shuffle)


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


def save_ae_training_history(history, filename):
    df = pd.DataFrame(history)
    df.to_csv(filename, index=False)
    print(f"AutoEncoder training history saved to {filename}")


def save_dqn_training_history(history, agent_type, reward_mode, filename):
    if history.get('episode_metrics'):
        metrics_df = pd.DataFrame(history['episode_metrics'])
        metrics_df['agent_type'] = agent_type
        metrics_df['reward_mode'] = reward_mode
        metrics_df.to_csv(filename, index=False)
        print(f"DQN training history saved to {filename}")

    stats_filename = filename.replace('.csv', '_stats.csv')
    stats_data = {
        'episode': list(range(len(history['episode_rewards']))),
        'reward': history['episode_rewards'],
        'steps': history['episode_lengths'],
        'epsilon': history['exploration_rates'],
    }
    if 'feature_utilization' in history:
        stats_data['feature_utilization'] = history['feature_utilization']

    stats_df = pd.DataFrame(stats_data)
    stats_df['agent_type'] = agent_type
    stats_df['reward_mode'] = reward_mode
    stats_df.to_csv(stats_filename, index=False)
    print(f"DQN training stats saved to {stats_filename}")


# -------------------------
# AutoEncoder Trainer
# -------------------------
def train_autoencoder(num_epochs=20):
    """Pre-train the autoencoder using Context Encoders methodology."""
    print("Training AutoEncoder...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs('models', exist_ok=True)

    autoencoder = AutoEncoder().to(device)
    discriminator = Discriminator().to(device)

    ae_optimizer = optim.Adam(autoencoder.parameters(), lr=1e-4)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=1e-4)

    train_loader = get_mnist_dataloader(batch_size=32, train=True)

    training_history = {
        'epoch': [],
        'ae_loss': [],
        'disc_loss': [],
        'recon_loss': [],
        'adv_loss': [],
        'perc_loss': [],
        'timestamp': []
    }

    for epoch in range(num_epochs):
        autoencoder.train()
        discriminator.train()

        epoch_ae_loss = 0.0
        epoch_disc_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_adv_loss = 0.0
        epoch_perc_loss = 0.0

        pbar = tqdm(train_loader, desc=f"AE Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)
            batch_size = images.size(0)

            masked_images, masks = create_masked_inputs(images)
            ae_input = torch.cat([masked_images, masks], dim=1)

            real_labels = torch.ones(batch_size, 1, 1, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1, 1, 1).to(device)

            # Train Discriminator
            disc_optimizer.zero_grad()
            real_output = discriminator(images)
            real_loss = torch.nn.functional.binary_cross_entropy(real_output, real_labels)

            with torch.no_grad():
                reconstructed, _, _ = autoencoder(ae_input)
            fake_output = discriminator(reconstructed.detach())
            fake_loss = torch.nn.functional.binary_cross_entropy(fake_output, fake_labels)

            disc_loss = (real_loss + fake_loss) / 2
            disc_loss.backward()
            disc_optimizer.step()

            # Train autoencoder (generator)
            ae_optimizer.zero_grad()
            reconstructed, _, _ = autoencoder(ae_input)
            ae_loss, loss_components = autoencoder.get_joint_loss(reconstructed, images, discriminator, real_labels)

            ae_loss.backward()
            ae_optimizer.step()

            # accumulate
            epoch_ae_loss += loss_components.get('total', ae_loss.item())
            epoch_disc_loss += disc_loss.item()
            epoch_recon_loss += loss_components.get('reconstruction', 0.0)
            epoch_adv_loss += loss_components.get('adversarial', 0.0)
            epoch_perc_loss += loss_components.get('perceptual', 0.0)

            pbar.set_postfix({
                'AE Loss': f"{loss_components.get('total', ae_loss.item()):.4f}",
                'Disc': f"{disc_loss.item():.4f}",
                'Recon': f"{loss_components.get('reconstruction', 0.0):.4f}"
            })

        num_batches = len(train_loader)
        avg_ae_loss = epoch_ae_loss / num_batches
        avg_disc_loss = epoch_disc_loss / num_batches
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_adv_loss = epoch_adv_loss / num_batches
        avg_perc_loss = epoch_perc_loss / num_batches

        training_history['epoch'].append(epoch + 1)
        training_history['ae_loss'].append(avg_ae_loss)
        training_history['disc_loss'].append(avg_disc_loss)
        training_history['recon_loss'].append(avg_recon_loss)
        training_history['adv_loss'].append(avg_adv_loss)
        training_history['perc_loss'].append(avg_perc_loss)
        training_history['timestamp'].append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
        print(f"  AE Total Loss: {avg_ae_loss:.4f}")
        print(f"  Discriminator Loss: {avg_disc_loss:.4f}")
        print(f"  Reconstruction Loss: {avg_recon_loss:.4f}")

        if (epoch + 1) % 10 == 0:
            torch.save(autoencoder.state_dict(), f"models/autoencoder_epoch_{epoch+1}.pth")
            torch.save(discriminator.state_dict(), f"models/discriminator_epoch_{epoch+1}.pth")
            print(f"Models saved at epoch {epoch+1}")

    torch.save(autoencoder.state_dict(), "models/autoencoder_final.pth")
    torch.save(discriminator.state_dict(), "models/discriminator_final.pth")
    save_ae_training_history(training_history, 'models/ae_training_history.csv')

    # (Optional) plotting - kept as earlier
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 3, 1); plt.plot(training_history['ae_loss']); plt.title('AutoEncoder Total Loss')
    plt.subplot(2, 3, 2); plt.plot(training_history['disc_loss']); plt.title('Discriminator Loss')
    plt.subplot(2, 3, 3); plt.plot(training_history['recon_loss']); plt.title('Reconstruction Loss')
    plt.subplot(2, 3, 4); plt.plot(training_history['adv_loss']); plt.title('Adversarial Loss')
    plt.subplot(2, 3, 5); plt.plot(training_history['perc_loss']); plt.title('Perceptual Loss')
    plt.tight_layout()
    plt.savefig('models/ae_training_losses.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("AutoEncoder training completed!")
    return autoencoder, discriminator


# -------------------------
# DQN Training
# -------------------------
def train_dqn_agent(autoencoder=None, discriminator=None, reward_mode="joint", num_episodes=200, use_feature_aware=True):
    """
    Train a DQN (feature-aware or standard) with the specified reward_mode.
    reward_mode may be: "l1", "l2", "joint", "pixel_rl_local", "pixel_rl_global", "pixel_rl_hybrid"
    """
    print(f"Training {'Feature-Aware ' if use_feature_aware else ''}DQN Agent with reward_mode='{reward_mode}'")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    action_size = 784 * 4

    if use_feature_aware:
        agent = FeatureAwareDQNAgent(action_size=action_size, ae=autoencoder, learning_rate=1e-4,
                                     epsilon_decay=0.998, epsilon_min=0.01, device=device)
    else:
        agent = DQNAgent(action_size=action_size, ae=autoencoder, learning_rate=1e-4,
                         epsilon_decay=0.998, epsilon_min=0.01, device=device)

    update_frequency = 4
    save_frequency = 50

    training_history = {
        'episode_rewards': [],
        'episode_lengths': [],
        'exploration_rates': [],
        'loss_history': [],
        'episode_metrics': [],
    }
    if use_feature_aware:
        training_history['feature_utilization'] = []

    for episode in range(num_episodes):
        # get an image
        train_loader = get_mnist_dataloader(batch_size=1, train=True, shuffle=True)
        image, _ = next(iter(train_loader))
        # convert to numpy image expected by env (user original code used squeeze().numpy())
        image_np = image.squeeze().cpu().numpy()  # note: still normalized around 0, can work with env._prepare_image that handles >1.0

        # random mask size
        mask_size = (random.randint(8, 16), random.randint(8, 16))

        env = InpaintingEnv(
            original_image=image_np,
            ae=autoencoder,
            discriminator=discriminator,
            mask_size=mask_size,
            device=device,
            reward_mode=reward_mode,
            use_feature_guidance=use_feature_aware
        )

        state = env.reset()
        total_reward = 0.0
        steps = 0
        done = False

        # Provide high intensity pixels to agent if supported
        high_intensity_pixels = env.get_high_intensity_pixels()
        try:
            agent.set_high_intensity_pixels(high_intensity_pixels)
        except Exception:
            pass

        # feature-util tracking
        feature_utilization = 0

        while not done:
            # fetch feature guidance (if env populates it)
            feature_guidance = env.get_feature_guidance() if use_feature_aware else None

            # AE features for agent (if used)
            ae_features = None
            if autoencoder is not None:
                with torch.no_grad():
                    # agent.act expects state in same format previously used
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    _, ae_features, _ = autoencoder(state_tensor)
                    ae_features = ae_features.squeeze().cpu().numpy()

            available_actions = env.get_available_actions()
            action = agent.act(state, available_actions, ae_features)

            next_state, reward, done, info = env.step(action)

            # after step, get next ae features
            next_ae_features = None
            if autoencoder is not None and not done:
                with torch.no_grad():
                    next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                    _, next_ae_features, _ = autoencoder(next_state_tensor)
                    next_ae_features = next_ae_features.squeeze().cpu().numpy()

            # store experience
            agent.remember(state, action, reward, next_state, done, ae_features, next_ae_features)

            # update bookkeeping
            state = next_state
            total_reward += reward
            steps += 1

            # training step
            if steps % update_frequency == 0 and len(agent.memory) >= agent.batch_size:
                loss = agent.replay()
                if loss is not None:
                    training_history['loss_history'].append(loss)

            # feature utilization count (if available)
            if use_feature_aware and feature_guidance is not None:
                fr = feature_guidance.get('feature_rich_pixels', [])
                if fr and (action // 4) in fr:
                    feature_utilization += 1

        # episode end
        agent.end_episode()

        final_metrics = env.get_current_metrics()
        final_metrics['episode'] = episode
        final_metrics['total_reward'] = total_reward
        final_metrics['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        training_history['episode_metrics'].append(final_metrics)

        training_history['episode_rewards'].append(total_reward)
        training_history['episode_lengths'].append(steps)
        training_history['exploration_rates'].append(agent.epsilon)
        if use_feature_aware:
            training_history['feature_utilization'].append(feature_utilization / steps if steps > 0 else 0)

        # Print progress periodically
        if (episode + 1) % 10 == 0 or episode == 0:
            avg_reward = np.mean(training_history['episode_rewards'][-10:])
            avg_length = np.mean(training_history['episode_lengths'][-10:])
            print(f"Episode {episode+1}/{num_episodes}: Reward={total_reward:.2f}, Steps={steps}, AvgReward(last10)={avg_reward:.2f}")
            print(f"  Epsilon={agent.epsilon:.3f}, Memory={len(agent.memory)}")
            print(f"  PSNR={final_metrics.get('psnr', 0):.2f}, SSIM={final_metrics.get('ssim', 0):.4f}")
            print(f"  Filled={final_metrics.get('filled_pixels', 'N/A')}, Remaining={final_metrics.get('remaining_pixels', 'N/A')}")

        # checkpoints
        if (episode + 1) % save_frequency == 0:
            agent.save(f"models/dqn_agent_{reward_mode}_episode_{episode+1}.pth")
            save_dqn_training_history(training_history, "FeatureAware" if use_feature_aware else "Standard",
                                     reward_mode, f"models/dqn_training_history_{reward_mode}_episode_{episode+1}.csv")
            print(f"Saved model and history at episode {episode+1}")

    # Final save & plotting
    agent.save(f"models/dqn_agent_{reward_mode}_final.pth")
    save_dqn_training_history(training_history, "FeatureAware" if use_feature_aware else "Standard",
                             reward_mode, f"models/dqn_training_history_{reward_mode}_final.csv")

    plot_training_stats(training_history, reward_mode)
    print(f"DQN training with reward_mode='{reward_mode}' completed!")
    return agent, training_history


# -------------------------
# Plotting utilities
# -------------------------
def plot_training_stats(training_history, reward_mode):
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.plot(training_history['episode_rewards'], alpha=0.7)
    plt.title(f'Episode Rewards ({reward_mode})'); plt.xlabel('Episode'); plt.ylabel('Total Reward'); plt.grid(True, alpha=0.3)

    if len(training_history['episode_rewards']) > 10:
        moving_avg = np.convolve(training_history['episode_rewards'], np.ones(10)/10, mode='valid')
        plt.plot(range(9, len(training_history['episode_rewards'])), moving_avg, 'r-', linewidth=2, label='Moving Avg (10)')
        plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(training_history['episode_lengths'], alpha=0.7)
    plt.title('Episode Lengths'); plt.xlabel('Episode'); plt.ylabel('Steps'); plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(training_history['exploration_rates'])
    plt.title('Exploration Rate (Epsilon)'); plt.xlabel('Episode'); plt.ylabel('Epsilon'); plt.yscale('log'); plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 4)
    if training_history['loss_history']:
        plt.plot(training_history['loss_history'], alpha=0.7)
        plt.title('Training Loss'); plt.xlabel('Update Step'); plt.ylabel('Loss'); plt.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs('models', exist_ok=True)
    plt.savefig(f'models/dqn_training_stats_{reward_mode}.png', dpi=150, bbox_inches='tight')
    plt.close()

    if training_history.get('episode_metrics'):
        psnrs = [m.get('psnr', 0) for m in training_history['episode_metrics']]
        ssims = [m.get('ssim', 0) for m in training_history['episode_metrics']]
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1); plt.plot(psnrs); plt.title(f'PSNR Progress ({reward_mode})'); plt.xlabel('Episode'); plt.ylabel('PSNR (dB)'); plt.grid(True, alpha=0.3)
        plt.subplot(1, 2, 2); plt.plot(ssims); plt.title(f'SSIM Progress ({reward_mode})'); plt.xlabel('Episode'); plt.ylabel('SSIM'); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'models/quality_progress_{reward_mode}.png', dpi=150, bbox_inches='tight')
        plt.close()


# -------------------------
# Main entrypoint
# -------------------------
def main():
    os.makedirs('models', exist_ok=True)

    autoencoder_path = "models/autoencoder_final.pth"
    discriminator_path = "models/discriminator_final.pth"

    autoencoder = None
    discriminator = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(autoencoder_path) and os.path.exists(discriminator_path):
        print("Loading pre-trained AE & Discriminator...")
        autoencoder = AutoEncoder().to(device)
        autoencoder.load_state_dict(torch.load(autoencoder_path, map_location=device))
        autoencoder.eval()
        discriminator = Discriminator().to(device)
        discriminator.load_state_dict(torch.load(discriminator_path, map_location=device))
        discriminator.eval()
        print("Pre-trained models loaded.")
    else:
        print("Pretrained AE/Discriminator not found. Training AE from scratch for 5 epochs (quick).")
        autoencoder, discriminator = train_autoencoder(num_epochs=5)

    # Experiment set - add pixel_rl modes for comparison
    experiments = [
        # (use_feature_aware, reward_mode, episodes)
        (True,  "joint",           3),
        (False, "joint",           50),
        (True,  "l1",              50),
        (False, "l1",              50),
        (True,  "l2",              50),
        (False, "l2",              50),
        # Pixel-RL baselines (no guidance required)
        (False, "pixel_rl_local",  50),
        (False, "pixel_rl_global", 50),
        (False, "pixel_rl_hybrid", 50),
    ]

    results = {}
    for (use_feature_aware, reward_mode, episodes) in experiments:
        print("\n" + "="*60)
        print(f"Training: {'FeatureAware' if use_feature_aware else 'Standard'} agent, Reward={reward_mode}, Episodes={episodes}")
        print("="*60)
        agent, history = train_dqn_agent(autoencoder, discriminator, reward_mode=reward_mode,
                                         num_episodes=episodes, use_feature_aware=use_feature_aware)
        key = f"{'Feature' if use_feature_aware else 'Std'}_{reward_mode}"
        results[key] = {'agent': agent, 'history': history}

    print("\nAll experiments completed. Models and histories saved in 'models/'")
    return results


if __name__ == "__main__":
    main()

