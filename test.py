"""
test.py – Evaluation and comparison script for trained inpainting agents.
Supports both rectangular and scattered masks and logs LPIPS, PSNR, SSIM, Reward, etc.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from lpips import LPIPS

from env import InpaintingEnv
from networks.autoencoder import AutoEncoder
from networks.dqn_agent import FeatureAwareDQNAgent, DQNAgent


# ============================================================
#  1️⃣ Load model utilities
# ============================================================

def load_agent(agent_path, use_feature_aware, autoencoder, device):
    """Load a trained DQN or FeatureAware agent."""
    print(f"Loading agent from {agent_path} ...")
    action_size = 784 * 4

    if use_feature_aware:
        agent = FeatureAwareDQNAgent(action_size=action_size, ae=autoencoder, device=device)
    else:
        agent = DQNAgent(action_size=action_size, ae=autoencoder, device=device)

    checkpoint = torch.load(agent_path, map_location=device)
    state_dict = checkpoint['online_state_dict'] if 'online_state_dict' in checkpoint else checkpoint
    agent.online_network.load_state_dict(state_dict, strict=False)
    agent.target_network.load_state_dict(agent.online_network.state_dict())
    agent.epsilon = 0.0  # pure exploitation during testing
    print("✓ Agent loaded successfully.")
    return agent


# ============================================================
#  2️⃣ Test a single agent
# ============================================================

def test_agent(agent, autoencoder, test_loader, device, reward_mode="hybrid_perceptual", lpips_model=None):
    """Run evaluation on test dataset and record metrics."""
    print(f"\nEvaluating agent ({reward_mode}) ...")

    results = {'psnrs': [], 'ssims': [], 'rewards': [], 'steps': [], 'lpips': []}

    for idx, (img, _) in enumerate(tqdm(test_loader, desc="Testing")):
        image_np = img.squeeze().numpy()

        env = InpaintingEnv(
            image_np,
            ae=autoencoder,
            mask_size=(10, 10),
            reward_mode=reward_mode,
            device=device,
            use_feature_guidance=isinstance(agent, FeatureAwareDQNAgent)
        )
        if lpips_model is not None:
            env.lpips = lpips_model

        state = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done:
            with torch.no_grad():
                ae_features = None
                if isinstance(agent, FeatureAwareDQNAgent):
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    _, ae_features, _ = autoencoder(state_tensor)

                available_actions = env.get_available_actions()
                action = agent.act(state, available_actions, ae_features)
                next_state, reward, done, _ = env.step(action)

                state = next_state
                total_reward += reward
                steps += 1

        metrics = env.get_current_metrics()
        results['psnrs'].append(metrics['psnr'])
        results['ssims'].append(metrics['ssim'])
        results['lpips'].append(metrics['lpips'])
        results['rewards'].append(total_reward)
        results['steps'].append(steps)

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(f"models/test_results_{reward_mode}.csv", index=False)
    print(f"Results saved to models/test_results_{reward_mode}.csv")
    return {'results': results}


# ============================================================
#  3️⃣ Comparison across all trained agents
# ============================================================

def compare_all_agents_comprehensive(results):
    """Create comprehensive comparison of all trained agents."""
    print("Creating comprehensive agent comparison...")

    comparison_data = []
    for agent_key, test_result in results.items():
        results_data = test_result['results']
        parts = agent_key.split('_')
        agent_type = parts[0]
        reward_mode = '_'.join(parts[1:])

        comparison_data.append({
            'agent_type': agent_type,
            'reward_mode': reward_mode,
            'avg_psnr': np.mean(results_data['psnrs']),
            'std_psnr': np.std(results_data['psnrs']),
            'avg_ssim': np.mean(results_data['ssims']),
            'std_ssim': np.std(results_data['ssims']),
            'avg_steps': np.mean(results_data['steps']),
            'std_steps': np.std(results_data['steps']),
            'avg_reward': np.mean(results_data['rewards']),
            'std_reward': np.std(results_data['rewards']),
            'success_rate': np.mean([1 if p > 20 and s > 0.6 else 0 for p, s in zip(results_data['psnrs'], results_data['ssims'])]),
            'total_tested': len(results_data['psnrs'])
        })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv('models/all_agents_comprehensive_comparison.csv', index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    metrics = ['avg_psnr', 'avg_ssim', 'avg_steps', 'avg_reward']
    metric_names = ['PSNR (dB)', 'SSIM', 'Steps', 'Reward']

    for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        agent_labels = [f"{row['agent_type']}\n{row['reward_mode']}" for _, row in comparison_df.iterrows()]
        values = comparison_df[metric].values
        std_column = f"std_{metric.replace('avg_', '')}"
        errors = comparison_df[std_column].values

        bars = axes[i].bar(range(len(agent_labels)), values,
                           yerr=errors, capsize=5,
                           color=['skyblue' if 'feature' in label else 'lightcoral' for label in agent_labels],
                           alpha=0.7, ecolor='black')
        axes[i].set_xlabel('Agent Configuration')
        axes[i].set_ylabel(metric_name)
        axes[i].set_title(f'{metric_name} by Agent Configuration (with std dev)')
        axes[i].set_xticks(range(len(agent_labels)))
        axes[i].set_xticklabels(agent_labels, rotation=45, ha='right')
        axes[i].grid(True, alpha=0.3)
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                         f'{value:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('models/all_agents_comprehensive_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n🏁 Comprehensive agent comparison completed!")
    print(f"Tested on {comparison_df['total_tested'].iloc[0]} samples per agent\n")
    print(comparison_df.to_string(index=False))

    print("\n🏆 BEST PERFORMING AGENTS:")
    if len(comparison_df) > 0:
        best_psnr = comparison_df.loc[comparison_df['avg_psnr'].idxmax()]
        best_ssim = comparison_df.loc[comparison_df['avg_ssim'].idxmax()]
        fastest = comparison_df.loc[comparison_df['avg_steps'].idxmin()]
        highest_reward = comparison_df.loc[comparison_df['avg_reward'].idxmax()]

        print(f"Best PSNR: {best_psnr['agent_type']} with {best_psnr['reward_mode']} ({best_psnr['avg_psnr']:.2f} ± {best_psnr['std_psnr']:.2f} dB)")
        print(f"Best SSIM: {best_ssim['agent_type']} with {best_ssim['reward_mode']} ({best_ssim['avg_ssim']:.4f} ± {best_ssim['std_ssim']:.4f})")
        print(f"Fastest: {fastest['agent_type']} with {fastest['reward_mode']} ({fastest['avg_steps']:.1f} ± {fastest['std_steps']:.1f} steps)")
        print(f"Highest Reward: {highest_reward['agent_type']} with {highest_reward['reward_mode']} ({highest_reward['avg_reward']:.3f} ± {highest_reward['std_reward']:.3f})")


# ============================================================
#  4️⃣ Main evaluation driver
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TEST] Using device: {device}")

    os.makedirs("models", exist_ok=True)

    # Load autoencoder
    autoencoder = AutoEncoder().to(device)
    autoencoder.load_state_dict(torch.load("models/autoencoder_final.pth", map_location=device))
    autoencoder.eval()

    # Initialize LPIPS once
    lpips_model = LPIPS(net='vgg').to(device).eval()

    # Prepare test dataset
    from torchvision import datasets, transforms
    transform = transforms.Compose([transforms.ToTensor()])
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST(root="./data", train=False, transform=transform, download=True),
        batch_size=1,
        shuffle=False
    )

    # Agents to test
    reward_modes = ['psnr_delta', 'ssim_delta', 'lpips_delta', 'hybrid_perceptual']
    agent_types = ['standard', 'featureaware']

    results = {}

    for agent_type in agent_types:
        for reward_mode in reward_modes:
            agent_path = f"models/dqn_agent_{reward_mode}_final.pth"
            if not os.path.exists(agent_path):
                print(f"Skipping {agent_type}_{reward_mode} (not found)")
                continue

            use_feature_aware = (agent_type == 'featureaware')
            agent = load_agent(agent_path, use_feature_aware, autoencoder, device)

            key = f"{agent_type}_{reward_mode}"
            results[key] = test_agent(agent, autoencoder, test_loader, device, reward_mode, lpips_model)

    # Compare all
    compare_all_agents_comprehensive(results)
    print("\n[TEST] All agent evaluations completed successfully ✅")


if __name__ == "__main__":
    main()
