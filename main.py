import argparse
import os
import torch
import sys
from datetime import datetime

sys.path.append('.')

def setup_environment():
    """Create necessary directories."""
    directories = [
        'models',
        'models/train_visualizations', 
        'models/test_visualizations',
        'models/dataset_visualizations',
        'models/reconstruction_comparisons',
        'models/feature_guidance', 
        'models/intermediate_steps'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Environment setup complete")

def get_device(device_arg):
    """Determine the best device to use."""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Auto-detected device: {device}")
        return device
    else:
        device = torch.device(device_arg)
        print(f"Using specified device: {device}")
        return device

def main():
    parser = argparse.ArgumentParser(
        description='Feature-Guided Image Inpainting with DQN Agents',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
  
  # Train all models (default)
  python main.py --mode train
  
  # Test specific reward system
  python main.py --mode test --reward-system joint --num-tests 30
  
  # Visualize results
  python main.py --mode visualize
  
  # Train with custom parameters
  python main.py --mode train --reward-system l1 --num-episodes 500 --device cuda

 REWARD SYSTEMS:
  joint      - Joint loss (L2 + Adversarial + Perceptual) with feature guidance
  l1         - L1 loss with feature guidance  
  l2         - L2 loss with feature guidance
  all        - All reward systems (default)
        '''
    )
    
    parser.add_argument('--mode', type=str, 
                       choices=['train', 'test', 'visualize'],
                       default='train', 
                       help='Operation mode: train, test, or visualize')
    
    parser.add_argument('--reward-system', type=str, 
                       choices=['joint', 'l1', 'l2', 'all'],
                       default='all', 
                       help='Reward system to use')
    
    parser.add_argument('--device', type=str, 
                       default='auto', 
                       help='Device to use: auto, cuda, cpu')
    
    parser.add_argument('--num-tests', type=int, 
                       default=20, 
                       help='Number of test cases (for test mode)')
    
    parser.add_argument('--num-episodes', type=int, 
                       default=200, 
                       help='Number of training episodes (for train mode)')
    
    parser.add_argument('--num-epochs', type=int, 
                       default=20, 
                       help='Number of autoencoder training epochs (for train mode)')
    
    args = parser.parse_args()
    
    # Setup environment
    setup_environment()
    
    # Set device
    device = get_device(args.device)
    
    print(f"Mode: {args.mode}")
    print(f"Reward system: {args.reward_system}")
    if args.mode == 'train':
        print(f"Episodes: {args.num_episodes}")
        print(f"Epochs: {args.num_epochs}")
    elif args.mode == 'test':
        print(f"Tests: {args.num_tests}")
    
    # Record start time
    start_time = datetime.now()
    
    try:
        if args.mode == 'train':
            print("=" * 60)
            print("TRAINING MODE")
            print("=" * 60)
            
            from train import main as train_main
            
            if args.reward_system == 'all':
                print("Training all reward systems...")
                train_main()
            else:
                print(f"Training {args.reward_system} reward system...")
                from train import train_autoencoder, train_dqn_agent
                
                # Train or load autoencoder
                autoencoder_path = "models/autoencoder_final.pth"
                if not os.path.exists(autoencoder_path):
                    print("Training AutoEncoder...")
                    autoencoder, discriminator = train_autoencoder(num_epochs=args.num_epochs)
                else:
                    print("Loading pre-trained AutoEncoder...")
                    from networks.autoencoder import AutoEncoder, Discriminator
                    autoencoder = AutoEncoder().to(device)
                    autoencoder.load_state_dict(torch.load(autoencoder_path, map_location=device))
                    autoencoder.eval()
                    discriminator = None
                
                # Train DQN agent - all are feature-aware in new code
                print(f"Training DQN agent ({args.reward_system}) for {args.num_episodes} episodes...")
                agent, history = train_dqn_agent(
                    autoencoder=autoencoder,
                    discriminator=discriminator,
                    reward_mode=args.reward_system,
                    num_episodes=args.num_episodes,
                    use_feature_aware=True  # All agents are feature-aware in new structure
                )
                
                print(f"Training completed for {args.reward_system}")
        
        elif args.mode == 'test':
            print("=" * 60)
            print("TESTING MODE")
            print("=" * 60)
            
            from test import main as test_main
            
            if args.reward_system == 'all':
                print("Testing all reward systems...")
                test_main(num_tests=args.num_tests, device=device)
            else:
                print(f"Testing {args.reward_system} reward system...")
                from test import test_single_agent
                
                agent_path = f'models/dqn_agent_{args.reward_system}_final.pth'
                
                if not os.path.exists(agent_path):
                    print(f"✗ Agent not found: {agent_path}")
                    print("Available agents:")
                    for file in os.listdir('models'):
                        if file.startswith('dqn_agent_') and file.endswith('.pth'):
                            print(f"  - {file}")
                    return
                
                autoencoder_path = "models/autoencoder_final.pth"
                if not os.path.exists(autoencoder_path):
                    print("AutoEncoder not found. Please train models first.")
                    return
                
                test_single_agent(
                    agent_path=agent_path,
                    autoencoder_path=autoencoder_path,
                    num_tests=args.num_tests,
                    device=device
                )
        
        elif args.mode == 'visualize':
            print("=" * 60)
            print("VISUALIZATION MODE")
            print("=" * 60)
            
            from visualize import main as visualize_main
            visualize_main()
    
    except KeyboardInterrupt:
        print("\nOperation interrupted by user")
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
    
    # Calculate execution time
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\n Total execution time: {duration}")

if __name__ == "__main__":
    main()