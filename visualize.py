import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from datetime import datetime
from matplotlib.backends.backend_pdf import PdfPages

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from env import InpaintingEnv
from networks.autoencoder import AutoEncoder
from networks.dqn_agent import DQNAgent, FeatureAwareDQNAgent

#TODO: Move to utils file.
def get_mnist_dataloader(batch_size=32, train=True, shuffle=True):
    """Get MNIST dataloader with proper normalization - matches train.py"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def load_training_history(filename):
    """Load training history from CSV files - matches train.py saving format"""
    if filename.endswith('.csv') and os.path.exists(filename):
        df = pd.read_csv(filename)
        # Convert stringified lists/dicts back to Python objects
        for col in df.columns:
            if df[col].dtype == object:
                try:
                    # Try to parse as JSON for episode_metrics
                    if col == 'episode_metrics' and df[col].notna().any():
                        df[col] = df[col].apply(lambda x: eval(x) if pd.notna(x) and x.startswith('{') else x)
                except:
                    pass
        return df
    return None

def load_agent_compat(agent_path, action_size, autoencoder, device):
    """Load agent with compatibility handling - matches train.py model saving"""
    try:
        # Determine agent type from filename - matches train.py naming convention
        filename = os.path.basename(agent_path)
        use_feature_aware = 'feature' in filename or 'no_feature' not in filename
        
        # Create appropriate agent
        if use_feature_aware:
            agent = FeatureAwareDQNAgent(action_size, ae=autoencoder, device=device)
        else:
            agent = DQNAgent(action_size, ae=autoencoder, device=device)
        
        # Load checkpoint - matches train.py saving format
        checkpoint = torch.load(agent_path, map_location=device)
        agent.online_network.load_state_dict(checkpoint['online_state_dict'])
        agent.target_network.load_state_dict(checkpoint['online_state_dict'])  # Use online for both during testing
        agent.epsilon = checkpoint.get('epsilon', 0.01)
        
        return agent
        
    except Exception as e:
        print(f"Error loading agent {agent_path}: {e}")
        print("Creating new agent with default weights...")
        if 'feature' in agent_path or 'no_feature' not in agent_path:
            return FeatureAwareDQNAgent(action_size, ae=autoencoder, device=device)
        else:
            return DQNAgent(action_size, ae=autoencoder, device=device)

def visualize_training_comparison():
    """Compare training progress across all agents - matches train.py CSV format"""
    print("Creating training progress comparison...")
    
    # Define all possible training histories - matches train.py naming convention
    history_files = [
        'models/dqn_training_history_joint_final.csv',
        'models/dqn_training_history_l1_final.csv', 
        'models/dqn_training_history_l2_final.csv',
        'models/dqn_training_history_joint_no_feature_final.csv',
        'models/dqn_training_history_l1_no_feature_final.csv',
        'models/dqn_training_history_l2_no_feature_final.csv',
    ]
    
    # Filter to existing files
    existing_files = [f for f in history_files if os.path.exists(f)]
    
    if not existing_files:
        print("No training history files found")
        return
    
    # Create figure with appropriate size
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(existing_files)))
    has_data = False
    
    for i, history_file in enumerate(existing_files):
        history = load_training_history(history_file)
        if history is not None and not history.empty:
            has_data = True
            agent_name = os.path.basename(history_file).replace('dqn_training_history_', '').replace('_final.csv', '')
            
            # Plot episode rewards - matches train.py column names
            if 'episode_rewards' in history.columns:
                rewards = history['episode_rewards'].dropna().values
                if len(rewards) > 0:
                    axes[0].plot(rewards, label=agent_name, color=colors[i], alpha=0.7, linewidth=1)
            
            # Plot PSNR progress - matches train.py episode_metrics structure
            if 'episode_metrics' in history.columns:
                metrics_data = history['episode_metrics'].dropna()
                if len(metrics_data) > 0:
                    psnrs = []
                    for metric in metrics_data:
                        if isinstance(metric, dict) and 'psnr' in metric:
                            psnrs.append(metric['psnr'])
                        elif isinstance(metric, str) and 'psnr' in metric:
                            try:
                                metric_dict = eval(metric)
                                psnrs.append(metric_dict.get('psnr', 0))
                            except:
                                pass
                    if psnrs:
                        axes[1].plot(psnrs, label=agent_name, color=colors[i], alpha=0.7, linewidth=1)
    
    if not has_data:
        print("No valid training data found in history files")
        plt.close()
        return
    
    # Configure subplots
    axes[0].set_title('Training Rewards Progress')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('PSNR Progress During Training')
    axes[1].set_xlabel('Episode') 
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].grid(True, alpha=0.3)
    
    # Add legend if we have data
    if has_data:
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # Plot test results comparison if available - matches test.py output
    if os.path.exists('models/all_agents_comparison.pkl'):
        try:
            with open('models/all_agents_comparison.pkl', 'rb') as f:
                test_results = pickle.load(f)
            
            agent_names = list(test_results.keys())
            psnr_means = [np.mean(test_results[name]['psnrs']) for name in agent_names]
            ssim_means = [np.mean(test_results[name]['ssims']) for name in agent_names]
            
            x = np.arange(len(agent_names))
            width = 0.35
            
            axes[2].bar(x - width/2, psnr_means, width, label='PSNR', alpha=0.7, color='skyblue')
            axes[2].bar(x + width/2, ssim_means, width, label='SSIM', alpha=0.7, color='lightcoral')
            axes[2].set_title('Test Performance Comparison')
            axes[2].set_xlabel('Agent Type')
            axes[2].set_ylabel('Score')
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(agent_names, rotation=45, ha='right')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(psnr_means):
                axes[2].text(i - width/2, v + 0.1, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
            for i, v in enumerate(ssim_means):
                axes[2].text(i + width/2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
                
        except Exception as e:
            print(f"Could not load test results: {e}")
            axes[2].text(0.5, 0.5, 'No Test Results', ha='center', va='center', transform=axes[2].transAxes)
            axes[2].set_title('Test Performance Comparison')
    
    # Add success rate if available - matches test.py summary format
    if os.path.exists('models/all_agents_summary.csv'):
        try:
            summary_df = pd.read_csv('models/all_agents_summary.csv')
            if not summary_df.empty and 'success_rate' in summary_df.columns:
                axes[3].bar(summary_df['agent'], summary_df['success_rate'], 
                           alpha=0.7, color='lightgreen')
                axes[3].set_title('Success Rate Comparison\n(PSNR>20 & SSIM>0.6)')
                axes[3].set_xlabel('Agent Type')
                axes[3].set_ylabel('Success Rate')
                axes[3].tick_params(axis='x', rotation=45)
                axes[3].grid(True, alpha=0.3)
                
                # Add value labels
                for i, v in enumerate(summary_df['success_rate']):
                    axes[3].text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
            else:
                axes[3].text(0.5, 0.5, 'No Success Rate Data', ha='center', va='center', transform=axes[3].transAxes)
                axes[3].set_title('Success Rate Comparison')
        except Exception as e:
            print(f"Could not load success rate data: {e}")
            axes[3].text(0.5, 0.5, 'No Success Rate Data', ha='center', va='center', transform=axes[3].transAxes)
            axes[3].set_title('Success Rate Comparison')
    
    plt.tight_layout()
    plt.savefig('models/training_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Training comparison visualization created!")

def visualize_feature_guidance():
    """Visualize how feature guidance affects agent behavior."""
    print("Creating feature guidance visualizations...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load autoencoder - matches train.py model saving
    autoencoder = AutoEncoder().to(device)
    if os.path.exists('models/autoencoder_final.pth'):
        autoencoder.load_state_dict(torch.load('models/autoencoder_final.pth', map_location=device))
        autoencoder.eval()
    else:
        print("Autoencoder not found, skipping feature guidance visualization")
        return
    
    # Test image
    try:
        test_loader = get_mnist_dataloader(batch_size=1, train=False, shuffle=True)
        image, label = next(iter(test_loader))
        original_image = image.squeeze().numpy()
    except Exception as e:
        print(f"Could not load test image: {e}")
        return
    
    # Create environment with feature guidance - matches env.py parameters
    env = InpaintingEnv(
        original_image, 
        ae=autoencoder,
        mask_size=(12, 12),
        device=device,
        reward_mode='joint',
        use_feature_guidance=True,
        max_steps=200
    )
    
    state = env.reset()
    
    # Get feature guidance - matches env.py get_feature_guidance method
    feature_guidance = env.get_feature_guidance()
    
    # Create figure with safe subplot indexing
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # First row: Original, Masked, Guidance Map
    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(env.current_image, cmap='gray')
    axes[0, 1].set_title('Masked Image')
    axes[0, 1].axis('off')
    
    # Feature guidance map
    if feature_guidance and 'feature_guidance_map' in feature_guidance:
        guidance_map = feature_guidance['feature_guidance_map']
        # Ensure 2D array
        if guidance_map.ndim > 2:
            guidance_map = guidance_map.squeeze()
        if guidance_map.ndim > 2:
            guidance_map = np.mean(guidance_map, axis=0)
            
        im = axes[0, 2].imshow(guidance_map, cmap='hot')
        axes[0, 2].set_title('Feature Guidance Map')
        axes[0, 2].axis('off')
        plt.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04)
    else:
        axes[0, 2].axis('off')
        axes[0, 2].set_title('No Guidance Map')
    
    # Second row: Agent steps - FIXED INDEXING
    agent_path = 'models/dqn_agent_joint_final.pth'
    intermediate_states = []
    
    if os.path.exists(agent_path):
        try:
            # Use compatibility loading
            agent = load_agent_compat(agent_path, 784*4, autoencoder, device)
            agent.epsilon = 0.01
            
            # Run a few steps to show behavior
            state = env.reset()
            intermediate_states = [env.current_image.copy()]
            
            for step in range(10):  # Show first 10 steps
                ae_features = None
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    _, ae_features, _ = autoencoder(state_tensor)
                    ae_features = ae_features.squeeze().cpu().numpy()
                
                available_actions = env.get_available_actions()
                if available_actions:
                    action = agent.act(state, available_actions, ae_features)
                    state, _, done, _ = env.step(action)
                    intermediate_states.append(env.current_image.copy())
                    
                    if done:
                        break
            
            print(f"Generated {len(intermediate_states)} intermediate states")
            
        except Exception as e:
            print(f"Could not run agent: {e}")
            intermediate_states = []
    
    # Show intermediate steps with safe indexing
    steps_to_show = min(3, len(intermediate_states))
    for i in range(3):
        if i < steps_to_show:
            axes[1, i].imshow(intermediate_states[i], cmap='gray')
            axes[1, i].set_title(f'Step {i}')
            axes[1, i].axis('off')
        else:
            axes[1, i].axis('off')
            axes[1, i].set_title(f'Step {i}\n(No data)')
    
    plt.tight_layout()
    plt.savefig('models/feature_guidance_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Feature guidance visualization created!")

def visualize_agent_strategies():
    """Visualize different agent strategies side by side."""
    print("Creating agent strategies comparison...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load autoencoder
    autoencoder = AutoEncoder().to(device)
    if os.path.exists('models/autoencoder_final.pth'):
        autoencoder.load_state_dict(torch.load('models/autoencoder_final.pth', map_location=device))
        autoencoder.eval()
    else:
        print("Autoencoder not found, skipping agent strategies")
        return
    
    # Test image
    try:
        test_loader = get_mnist_dataloader(batch_size=1, train=False, shuffle=True)
        image, label = next(iter(test_loader))
        original_image = image.squeeze().numpy()
    except Exception as e:
        print(f"Could not load test image: {e}")
        return
    
    # Agents to compare - matches train.py agent naming convention
    agents_to_test = [
        ('Feature-Aware\nJoint', 'models/dqn_agent_joint_final.pth', True, 'joint'),
        ('Standard\nJoint', 'models/dqn_agent_joint_no_feature_final.pth', False, 'joint'),
    ]
    
    # Filter out agents that don't exist
    agents_to_test = [agent for agent in agents_to_test if os.path.exists(agent[1])]
    
    if not agents_to_test:
        print("No agents found for comparison")
        return
    
    # Create figure with dynamic rows
    fig, axes = plt.subplots(len(agents_to_test), 5, figsize=(20, 4 * len(agents_to_test)))
    
    # Handle single row case
    if len(agents_to_test) == 1:
        axes = axes.reshape(1, -1)
    
    for row, (agent_name, agent_path, use_feature, reward_mode) in enumerate(agents_to_test):
        try:
            # Use compatibility loading
            agent = load_agent_compat(agent_path, 784*4, autoencoder, device)
            agent.epsilon = 0.01
            
            # Run episode
            env = InpaintingEnv(
                original_image,
                ae=autoencoder,
                mask_size=(10, 10),
                device=device,
                reward_mode=reward_mode,
                use_feature_guidance=use_feature,
                max_steps=200
            )
            
            state = env.reset()
            states = [env.current_image.copy()]
            
            done = False
            step_count = 0
            while not done and step_count < 100:  # Limit steps for visualization
                ae_features = None
                if autoencoder:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                        _, ae_features, _ = autoencoder(state_tensor)
                        ae_features = ae_features.squeeze().cpu().numpy()
                
                available_actions = env.get_available_actions()
                if not available_actions:
                    break
                    
                action = agent.act(state, available_actions, ae_features)
                state, _, done, _ = env.step(action)
                states.append(env.current_image.copy())
                step_count += 1
            
            # Plot results with safe indexing
            steps_to_show = [0, len(states)//4, len(states)//2, 3*len(states)//4, -1]
            steps_to_show = [min(s, len(states)-1) for s in steps_to_show]
            
            for col, step_idx in enumerate(steps_to_show):
                axes[row, col].imshow(states[step_idx], cmap='gray')
                axes[row, col].set_title(f'{agent_name}\nStep {step_idx}')
                axes[row, col].axis('off')
                
        except Exception as e:
            print(f"Failed to test agent {agent_name}: {e}")
            for col in range(5):
                axes[row, col].axis('off')
                axes[row, col].set_title(f'{agent_name}\nFailed')
    
    plt.tight_layout()
    plt.savefig('models/agent_strategies_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Agent strategies visualization created!")

def visualize_autoencoder_comparison():
    """Compare RL agents against AutoEncoder-only reconstruction."""
    print("Creating AutoEncoder comparison visualization...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load autoencoder
    autoencoder = AutoEncoder().to(device)
    if not os.path.exists('models/autoencoder_final.pth'):
        print("Autoencoder model not found, skipping comparison")
        return
    
    autoencoder.load_state_dict(torch.load('models/autoencoder_final.pth', map_location=device))
    autoencoder.eval()
    
    # Test image
    try:
        test_loader = get_mnist_dataloader(batch_size=1, train=False, shuffle=True)
        image, label = next(iter(test_loader))
        original_image = image.squeeze().numpy()
    except Exception as e:
        print(f"Could not load test image: {e}")
        return
    
    # Create environment for masking
    env = InpaintingEnv(
        original_image, 
        ae=autoencoder,
        mask_size=(12, 12),
        device=device,
        reward_mode='joint',
        max_steps=200
    )
    
    # Get masked image
    masked_state = env.reset()
    masked_image = env.current_image.copy()
    mask = env.mask.copy()
    
    # AutoEncoder reconstruction - matches autoencoder.py forward pass
    with torch.no_grad():
        # Prepare 2-channel input for AE (image + mask)
        masked_tensor = torch.cat([
            torch.FloatTensor(masked_image).unsqueeze(0).unsqueeze(0),
            torch.FloatTensor(mask).unsqueeze(0).unsqueeze(0)
        ], dim=1).to(device)
        
        ae_reconstruction, _, _ = autoencoder(masked_tensor)
        ae_reconstruction = ae_reconstruction.squeeze().cpu().numpy()
    
    # Test RL agents - matches test.py agent testing
    rl_results = {}
    agents_to_test = [
        ('Feature-Aware\nJoint', 'models/dqn_agent_joint_final.pth', True),
        ('Standard\nJoint', 'models/dqn_agent_joint_no_feature_final.pth', False),
    ]
    
    for agent_name, agent_path, use_feature in agents_to_test:
        if os.path.exists(agent_path):
            try:
                # Use compatibility loading
                agent = load_agent_compat(agent_path, 784*4, autoencoder, device)
                agent.epsilon = 0.01
                
                # Run episode
                env = InpaintingEnv(
                    original_image,
                    ae=autoencoder,
                    mask_size=(12, 12),
                    device=device,
                    reward_mode='joint',
                    use_feature_guidance=use_feature,
                    max_steps=200
                )
                
                state = env.reset()
                done = False
                step_count = 0
                while not done and step_count < 200:
                    ae_features = None
                    if autoencoder:
                        with torch.no_grad():
                            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                            _, ae_features, _ = autoencoder(state_tensor)
                            ae_features = ae_features.squeeze().cpu().numpy()
                    
                    available_actions = env.get_available_actions()
                    if not available_actions:
                        break
                        
                    action = agent.act(state, available_actions, ae_features)
                    state, _, done, _ = env.step(action)
                    step_count += 1
                
                rl_reconstruction = env.render()
                rl_results[agent_name] = rl_reconstruction
                print(f"Completed testing {agent_name}")
                
            except Exception as e:
                print(f"Failed to test agent {agent_name}: {e}")
    
    # Create comparison visualization with safe indexing
    methods = ['Original', 'Masked', 'AutoEncoder\nOnly'] + list(rl_results.keys())
    images = [original_image, masked_image, ae_reconstruction] + [rl_results[name] for name in rl_results]
    
    num_methods = len(methods)
    fig, axes = plt.subplots(2, num_methods, figsize=(4*num_methods, 8))
    
    # First row: Images
    for i, (img, title) in enumerate(zip(images, methods)):
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title(title, fontsize=12)
        axes[0, i].axis('off')
        
        # Calculate metrics for reconstructions
        if i >= 2:  # For reconstructions (AE and RL agents)
            psnr_val = psnr(original_image, img, data_range=1.0)
            ssim_val = ssim(original_image, img, data_range=1.0)
            axes[0, i].set_xlabel(f'PSNR: {psnr_val:.2f} dB\nSSIM: {ssim_val:.4f}', fontsize=10)
    
    # Second row: Difference from original
    for i, (img, title) in enumerate(zip(images, methods)):
        if i > 0:  # Skip original
            diff = np.abs(original_image - img)
            im = axes[1, i].imshow(diff, cmap='hot', vmin=0, vmax=1)
            axes[1, i].set_title(f'{title}\nDifference', fontsize=12)
            axes[1, i].axis('off')
            
            # Add colorbar for difference images
            plt.colorbar(im, ax=axes[1, i], fraction=0.046, pad=0.04)
    
    plt.suptitle('AutoEncoder vs RL Agents - Reconstruction Comparison', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.savefig('models/autoencoder_vs_rl_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create quantitative comparison table - matches test.py metrics
    comparison_data = []
    method_names = ['AutoEncoder Only'] + list(rl_results.keys())
    reconstructions = [ae_reconstruction] + [rl_results[name] for name in rl_results]
    
    for method, recon in zip(method_names, reconstructions):
        psnr_val = psnr(original_image, recon, data_range=1.0)
        ssim_val = ssim(original_image, recon, data_range=1.0)
        mse_val = np.mean((original_image - recon) ** 2)
        
        comparison_data.append({
            'Method': method,
            'PSNR': psnr_val,
            'SSIM': ssim_val,
            'MSE': mse_val
        })
    
    # Create bar chart comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    methods = [d['Method'] for d in comparison_data]
    psnrs = [d['PSNR'] for d in comparison_data]
    ssims = [d['SSIM'] for d in comparison_data]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, psnrs, width, label='PSNR', alpha=0.7, color='skyblue')
    ax1.set_title('PSNR Comparison (Higher is Better)')
    ax1.set_xlabel('Method')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)
    
    bars2 = ax2.bar(x, ssims, width, label='SSIM', alpha=0.7, color='lightcoral')
    ax2.set_title('SSIM Comparison (Higher is Better)')
    ax2.set_xlabel('Method')
    ax2.set_ylabel('SSIM')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, v in zip(bars1, psnrs):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.1, f'{v:.2f}', 
                ha='center', va='bottom', fontsize=9)
    
    for bar, v in zip(bars2, ssims):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f'{v:.4f}', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('models/quantitative_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save comparison data - matches test.py CSV format
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv('models/autoencoder_rl_comparison.csv', index=False)
    
    print("AutoEncoder comparison visualization created!")

def create_comprehensive_report():
    """Create a comprehensive PDF report with all visualizations."""
    print("Creating comprehensive report...")
    
    with PdfPages('models/comprehensive_report.pdf') as pdf:
        # Add training comparison
        if os.path.exists('models/training_comparison.png'):
            img = plt.imread('models/training_comparison.png')
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('Training Progress Comparison', fontsize=16)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
        
        # Add feature guidance visualization
        if os.path.exists('models/feature_guidance_visualization.png'):
            img = plt.imread('models/feature_guidance_visualization.png')
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('Feature Guidance Analysis', fontsize=16)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
        
        # Add agent strategies comparison
        if os.path.exists('models/agent_strategies_comparison.png'):
            img = plt.imread('models/agent_strategies_comparison.png')
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('Agent Strategies Comparison', fontsize=16)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
        
        # Add AutoEncoder comparison
        if os.path.exists('models/autoencoder_vs_rl_comparison.png'):
            img = plt.imread('models/autoencoder_vs_rl_comparison.png')
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('AutoEncoder vs RL Agents', fontsize=16)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
        
        # Add quantitative comparison
        if os.path.exists('models/quantitative_comparison.png'):
            img = plt.imread('models/quantitative_comparison.png')
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(img)
            ax.axis('off')
            ax.set_title('Quantitative Performance Comparison', fontsize=16)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
    
    print("Comprehensive report saved as 'models/comprehensive_report.pdf'")

def main():
    """Main visualization function."""
    print("Creating all visualizations...")
    
    os.makedirs('models', exist_ok=True)
    
    # Create all visualizations
    visualize_training_comparison()
    visualize_feature_guidance()
    visualize_agent_strategies()
    visualize_autoencoder_comparison()
    create_comprehensive_report()
    
    print("\n" + "="*50)
    print("VISUALIZATION COMPLETED!")
    print("="*50)
    print("Results saved in 'models' directory:")
    print("- training_comparison.png: Training progress across agents")
    print("- feature_guidance_visualization.png: Feature guidance analysis") 
    print("- agent_strategies_comparison.png: Agent behavior comparison")
    print("- autoencoder_vs_rl_comparison.png: AE vs RL reconstruction quality")
    print("- quantitative_comparison.png: PSNR/SSIM metrics comparison")
    print("- comprehensive_report.pdf: All results in one PDF")

if __name__ == "__main__":
    main()


 