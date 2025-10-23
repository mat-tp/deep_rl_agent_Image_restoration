"""
This file is used to generate the UI for the Inpainting Reinforcement system.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from PIL import Image, ImageTk
import numpy as np
import torch
import os
import threading
import time
from datetime import datetime

from env import InpaintingEnv
from networks.autoencoder import AutoEncoder, Discriminator
from networks.dqn_agent import DQNAgent, FeatureAwareDQNAgent
from dataset.utils import get_mnist_dataloader
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from train import train_autoencoder, train_dqn_agent
from test import test_single_agent, test_all_agents

# Application
class InpaintingUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Feature-Guided Inpainting System (RL)")
        self.root.geometry("1200x800")
        
        # Variables for state
        self.uploaded_image_path = tk.StringVar(value="No image selected.")
        self.selected_mask_type = tk.StringVar(value="Predefined Mask")
        self.current_image = None
        self.mask_size = (12, 12)
        self.reward_mode = tk.StringVar(value="joint")
        self.displayed_images = {'original': None, 'masked': None, 'inpainted': None}
        self.current_results = None
        self.training_history = {'ae': None, 'dqn': {}}
        self.test_results = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_models()

        # Initialize the Notebook (Tabbed Interface)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)

        # Create Tabs
        self.create_training_tab()
        self.create_testing_tab()
        self.create_visualization_tab()
        self.create_metrics_tab()

    def load_models(self):
        """Load the trained models with updated structure."""
        try:
            print(f"Loading models on {self.device}...")
            
            # Load AutoEncoder
            self.autoencoder = AutoEncoder().to(self.device)
            if os.path.exists("models/autoencoder_final.pth"):
                self.autoencoder.load_state_dict(torch.load("models/autoencoder_final.pth", map_location=self.device))
                self.autoencoder.eval()
                print("AutoEncoder loaded successfully")
            else:
                print("AutoEncoder not found")
                self.autoencoder = None
            
            # Load Discriminator
            self.discriminator = Discriminator().to(self.device)
            if os.path.exists("models/discriminator_final.pth"):
                self.discriminator.load_state_dict(torch.load("models/discriminator_final.pth", map_location=self.device))
                self.discriminator.eval()
                print("Discriminator loaded successfully")
            else:
                print("Discriminator not found")
                self.discriminator = None
            
            # Load DQN Agents - updated for new reward systems
            action_size = 784 * 4
            self.agents = {}
            reward_systems = ['joint', 'l1', 'l2']
            
            for mode in reward_systems:
                path = f"models/dqn_agent_{mode}_final.pth"
                if os.path.exists(path):
                    try:
                        # All agents are feature-aware in new structure
                        agent = FeatureAwareDQNAgent(action_size, ae=self.autoencoder, device=self.device)
                        agent.load(path)
                        self.agents[mode] = agent
                        print(f"{mode} agent loaded successfully")
                    except Exception as e:
                        print(f"Failed to load {mode} agent: {e}")
                        
			# Fallback to standard DQN
                        try:
                            agent = DQNAgent(action_size, ae=self.autoencoder, device=self.device)
                            agent.load(path)
                            self.agents[mode] = agent
                            print(f"{mode} agent loaded with standard DQN")
                        except:
                            print(f"Could not load {mode} agent")
            
            if not self.agents:
                print("No DQN agents loaded")
            else:
                print(f"Loaded {len(self.agents)} agents: {list(self.agents.keys())}")
                
        except Exception as e:
            print(f"Error loading models: {e}")
            messagebox.showerror("Model Loading Error", f"Failed to load models: {e}")

    # Training Tab
    def create_training_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Training")
        tab.grid_columnconfigure(0, weight=0)
        tab.grid_columnconfigure(1, weight=1)

        controls_frame = ttk.Frame(tab, padding="10", relief="groove")
        controls_frame.grid(row=0, column=0, sticky="ns", padx=10, pady=10)

        # Autoencoder Training
        ttk.Label(controls_frame, text="Autoencoder Training", font=('Arial', 10, 'bold')).pack(anchor='w', pady=5)
        ttk.Label(controls_frame, text="Epochs:").pack(anchor='w')
        self.ae_epochs = tk.IntVar(value=20)
        ttk.Entry(controls_frame, textvariable=self.ae_epochs, width=10).pack(pady=5)
        ttk.Button(controls_frame, text="Train AutoEncoder", command=self.start_ae_training).pack(fill='x', pady=5)

        # DQN Training
        ttk.Label(controls_frame, text="DQN Training", font=('Arial', 10, 'bold')).pack(anchor='w', pady=(15,5))
        ttk.Label(controls_frame, text="Reward System:").pack(anchor='w')
        self.dqn_mode = tk.StringVar(value="joint")
        ttk.Combobox(controls_frame, values=["joint", "l1", "l2"], 
                     textvariable=self.dqn_mode, state='readonly', width=10).pack(pady=5)
        
        ttk.Label(controls_frame, text="Episodes:").pack(anchor='w')
        self.dqn_episodes = tk.IntVar(value=200)
        ttk.Entry(controls_frame, textvariable=self.dqn_episodes, width=10).pack(pady=5)
        
        ttk.Button(controls_frame, text="Train DQN Agent", command=self.start_dqn_training).pack(fill='x', pady=5)

        # Progress
        self.train_progress = ttk.Progressbar(controls_frame, length=200, mode='determinate')
        self.train_progress.pack(pady=10)
        self.train_label = ttk.Label(controls_frame, text="Ready to train")
        self.train_label.pack()

        # Training Plot
        plot_frame = ttk.Frame(tab)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.train_fig = Figure(figsize=(6, 4), dpi=100)
        self.train_canvas = FigureCanvasTkAgg(self.train_fig, plot_frame)
        self.train_canvas.get_tk_widget().pack(expand=True, fill='both')
        self.train_ax = self.train_fig.add_subplot(111)
        self.train_ax.set_title("Training Progress")
        self.train_ax.set_xlabel("Episode")
        self.train_ax.set_ylabel("Reward")
        self.train_ax.grid(True, alpha=0.3)

    def start_ae_training(self):
        epochs = self.ae_epochs.get()
        threading.Thread(target=self._train_ae, args=(epochs,), daemon=True).start()

    def _train_ae(self, epochs):
        try:
            self.root.after(0, lambda: self.train_progress.config(value=0))
            self.root.after(0, lambda: self.train_label.config(text="Training AutoEncoder..."))
            
            autoencoder, discriminator = train_autoencoder(num_epochs=epochs)
            self.autoencoder = autoencoder
            self.discriminator = discriminator
            
            self.root.after(0, lambda: self.train_progress.config(value=100))
            self.root.after(0, lambda: self.train_label.config(text="AutoEncoder Training Complete"))
            messagebox.showinfo("Training", "Autoencoder training completed successfully!")
        except Exception as e:
            self.root.after(0, lambda: self.train_label.config(text=f"Error: {str(e)}"))
            messagebox.showerror("Training Error", f"AutoEncoder training failed: {e}")

    def start_dqn_training(self):
        mode = self.dqn_mode.get()
        episodes = self.dqn_episodes.get()
        threading.Thread(target=self._train_dqn, args=(mode, episodes), daemon=True).start()

    def _train_dqn(self, mode, episodes):
        try:
            self.root.after(0, lambda: self.train_progress.config(value=0))
            self.root.after(0, lambda: self.train_label.config(text=f"Training {mode} DQN..."))
            
            agent, history = train_dqn_agent(
                autoencoder=self.autoencoder,
                discriminator=self.discriminator,
                reward_mode=mode,
                num_episodes=episodes,
                use_feature_aware=True
            )
            self.agents[mode] = agent
            self.training_history['dqn'][mode] = history
            
            self.root.after(0, lambda: self._update_train_plot(history, mode))
            self.root.after(0, lambda: self.train_progress.config(value=100))
            self.root.after(0, lambda: self.train_label.config(text=f"{mode} DQN Training Complete"))
            messagebox.showinfo("Training", f"DQN ({mode}) training completed successfully!")
        except Exception as e:
            self.root.after(0, lambda: self.train_label.config(text=f"Error: {str(e)}"))
            messagebox.showerror("Training Error", f"DQN training failed: {e}")

    def _update_train_plot(self, history, mode):
        self.train_ax.clear()
        if history and 'episode_rewards' in history:
            rewards = history['episode_rewards']
            self.train_ax.plot(rewards, label=f"{mode} Rewards", alpha=0.7)
            self.train_ax.set_title(f"Training Rewards - {mode}")
            self.train_ax.set_xlabel("Episode")
            self.train_ax.set_ylabel("Reward")
            self.train_ax.legend()
            self.train_ax.grid(True, alpha=0.3)
        self.train_canvas.draw()

    # Testing and Inpainting Tab
    def create_testing_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Testing & Inpainting")
        tab.grid_columnconfigure(0, weight=0)
        tab.grid_columnconfigure(1, weight=1)

        controls_frame = ttk.Frame(tab, padding="10", relief="groove")
        controls_frame.grid(row=0, column=0, sticky="ns", padx=10, pady=10)

        # Image Input
        ttk.Label(controls_frame, text="1. Image Input", font=('Arial', 10, 'bold')).pack(anchor='w', pady=5)
        ttk.Button(controls_frame, text="Upload Image", command=self.upload_image).pack(fill='x', pady=5)
        ttk.Label(controls_frame, textvariable=self.uploaded_image_path, wraplength=200).pack(pady=5)

        # Mask Settings
        ttk.Label(controls_frame, text="2. Mask Settings", font=('Arial', 10, 'bold')).pack(anchor='w', pady=(15,5))
        ttk.Label(controls_frame, text="Mask Type:").pack(anchor='w')
        for mask_type in ["Predefined Mask", "Random Mask"]:
            ttk.Radiobutton(controls_frame, text=mask_type, variable=self.selected_mask_type, value=mask_type).pack(anchor='w')
        
        ttk.Label(controls_frame, text="Mask Size:").pack(anchor='w', pady=(10,0))
        self.mask_size_var = tk.StringVar(value="12x12")
        mask_combo = ttk.Combobox(controls_frame, values=["8x8", "10x10", "12x12", "14x14", "16x16"],
                                 textvariable=self.mask_size_var, state='readonly', width=8)
        mask_combo.pack(pady=5)
        mask_combo.bind('<<ComboboxSelected>>', self.update_mask_size)

        # Agent Selection
        ttk.Label(controls_frame, text="3. Agent Selection", font=('Arial', 10, 'bold')).pack(anchor='w', pady=(15,5))
        ttk.Label(controls_frame, text="Reward System:").pack(anchor='w')
        ttk.Combobox(controls_frame, values=["joint", "l1", "l2"], 
                     textvariable=self.reward_mode, state='readonly', width=8).pack(pady=5)

        # Actions
        ttk.Button(controls_frame, text="Run Inpainting", command=self.run_inpainting, 
                  style='Accent.TButton').pack(fill='x', pady=10)
        ttk.Button(controls_frame, text="Run Test Suite", command=self.run_test).pack(fill='x', pady=5)

        # Progress
        self.progress_bar = ttk.Progressbar(controls_frame, length=200, mode='determinate')
        self.progress_bar.pack(pady=10)
        self.progress_label = ttk.Label(controls_frame, text="Ready")
        self.progress_label.pack()

        # Image Viewer
        viewer_frame = ttk.Frame(tab)
        viewer_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        ttk.Label(viewer_frame, text="Image Viewer", font=('Arial', 11, 'bold')).pack(pady=5)
        
        # View type selector
        view_frame = ttk.Frame(viewer_frame)
        view_frame.pack(pady=5)
        self.view_type = tk.StringVar(value="original")
        ttk.Radiobutton(view_frame, text="Original", variable=self.view_type, 
                       value="original", command=self.update_display).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(view_frame, text="Masked", variable=self.view_type, 
                       value="masked", command=self.update_display).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(view_frame, text="Inpainted", variable=self.view_type, 
                       value="inpainted", command=self.update_display).pack(side=tk.LEFT, padx=5)
        
        # Canvas for image display
        self.canvas = tk.Canvas(viewer_frame, width=280, height=280, bg='white')
        self.canvas.pack(pady=10)
        
        # Metrics display
        self.metrics_display = tk.Text(viewer_frame, height=8, width=35, font=('Arial', 9))
        self.metrics_display.pack(pady=5)
        self.metrics_display.insert(tk.END, "Results here.")
        self.metrics_display.config(state=tk.DISABLED)

    def update_mask_size(self, event):
        size_str = self.mask_size_var.get()
        size = tuple(int(x) for x in size_str.split('x'))
        self.mask_size = size
        print(f"Mask size updated to: {self.mask_size}")

    def update_display(self):
        img_type = self.view_type.get()
        img = self.displayed_images.get(img_type, None)
        if img is not None:
            # Convert to PIL Image and resize for display
            pil_img = Image.fromarray(img)
            pil_img = pil_img.resize((280, 280), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(pil_img)
            
            self.canvas.delete("all")
            self.canvas.create_image(140, 140, image=photo)
            self.canvas.image = photo  # Keep a reference

    def run_inpainting(self):
        if not self.current_image:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return
        
        mode = self.reward_mode.get()
        if mode not in self.agents:
            messagebox.showerror("Agent Error", f"{mode} agent not loaded. Please train first.")
            return
        
        self.progress_bar['value'] = 0
        self.progress_label.config(text="Starting inpainting...")
        threading.Thread(target=self._run_inpainting, args=(mode,), daemon=True).start()

    def _run_inpainting(self, mode):
        try:
            agent = self.agents[mode]
            env = InpaintingEnv(
                self.current_image, 
                ae=self.autoencoder,
                mask_size=self.mask_size,
                device=self.device,
                reward_mode=mode,
                use_feature_guidance=True,
                max_steps=200
            )
            
            state = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            # Store intermediate images
            intermediate_images = [env.render().copy()]
            
            while not done:
                # Get AE features for feature-aware agent
                ae_features = None
                if self.autoencoder:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                        _, ae_features, _ = self.autoencoder(state_tensor)
                        ae_features = ae_features.squeeze().cpu().numpy()
                
                available_actions = env.get_available_actions()
                action = agent.act(state, available_actions, ae_features)
                state, reward, done, _ = env.step(action)
                total_reward += reward
                steps += 1
                
                # Update progress
                progress = (steps / 200) * 100
                self.root.after(0, lambda p=progress, s=steps: self._update_progress(p, s))
                
                # Capture intermediate state
                if steps % 20 == 0 or done:
                    intermediate_images.append(env.render().copy())
            
            # Final results
            final_image = env.render()
            self.displayed_images['masked'] = (intermediate_images[0] * 255).astype(np.uint8)
            self.displayed_images['inpainted'] = (final_image * 255).astype(np.uint8)
            
            # Calculate metrics
            self.current_results = {
                'ssim': ssim(self.current_image, final_image, data_range=1.0),
                'psnr': psnr(self.current_image, final_image, data_range=1.0),
                'steps': steps,
                'total_reward': total_reward,
                'agent_type': mode
            }
            
            self.root.after(0, self._finish_inpainting)
            
        except Exception as e:
            self.root.after(0, lambda: self._inpainting_error(str(e)))

    def run_test(self):
        self.progress_bar['value'] = 0
        self.progress_label.config(text="Running test suite...")
        threading.Thread(target=self._run_test, daemon=True).start()

    def _run_test(self):
        try:
            self.test_results = test_all_agents(num_tests=20, device=self.device)
            self.root.after(0, lambda: self.progress_bar.config(value=100))
            self.root.after(0, lambda: self.progress_label.config(text="Test Suite Complete"))
            messagebox.showinfo("Testing", "Test suite completed successfully!")
        except Exception as e:
            self.root.after(0, lambda: self._inpainting_error(str(e)))

    def _update_progress(self, progress, steps):
        self.progress_bar['value'] = progress
        self.progress_label.config(text=f"Step {steps}/200 - {progress:.1f}%")

    def _finish_inpainting(self):
        self.progress_bar['value'] = 100
        self.progress_label.config(text="Inpainting Complete!")
        self.update_metrics_display()
        self.view_type.set("inpainted")
        self.update_display()
        messagebox.showinfo("Inpainting Complete", 
                          f"PSNR: {self.current_results['psnr']:.2f} dB\n"
                          f"SSIM: {self.current_results['ssim']:.4f}\n"
                          f"Steps: {self.current_results['steps']}")

    def _inpainting_error(self, error_msg):
        self.progress_label.config(text="Error!")
        messagebox.showerror("Inpainting Error", f"An error occurred:\n{error_msg}")

    def update_metrics_display(self):
        if self.current_results:
            self.metrics_display.config(state=tk.NORMAL)
            self.metrics_display.delete(1.0, tk.END)
            
            metrics_text = f"""INPAINTING RESULTS
                Agent: {self.current_results['agent_type']}
                PSNR: {self.current_results['psnr']:.2f} dB
                SSIM: {self.current_results['ssim']:.4f}
                Steps Taken: {self.current_results['steps']}
                Total Reward: {self.current_results['total_reward']:.2f}
                """
            
            self.metrics_display.insert(tk.END, metrics_text)
            self.metrics_display.config(state=tk.DISABLED)

    # Visualization Tab
    def create_visualization_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Visualization")
        tab.grid_columnconfigure(0, weight=0)
        tab.grid_columnconfigure(1, weight=1)

        controls_frame = ttk.Frame(tab, padding="10", relief="groove")
        controls_frame.grid(row=0, column=0, sticky="ns", padx=10, pady=10)

        ttk.Label(controls_frame, text="Visualization Tools", font=('Arial', 10, 'bold')).pack(anchor='w', pady=5)
        
        viz_buttons = [
            ("Dataset Samples", self.viz_dataset),
            ("Training Progress", self.viz_training),
            ("Test Results", self.viz_test),
            ("Reconstruction Comparison", self.viz_recon_comparison),
            ("Feature Guidance", self.viz_feature_guidance),
            ("Intermediate Steps", self.viz_intermediate),
            ("Comprehensive Report", self.viz_comprehensive_report)
        ]
        
        for text, command in viz_buttons:
            ttk.Button(controls_frame, text=text, command=command).pack(fill='x', pady=2)

        # Visualization display
        plot_frame = ttk.Frame(tab)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.viz_fig = Figure(figsize=(6, 4), dpi=100)
        self.viz_canvas = FigureCanvasTkAgg(self.viz_fig, plot_frame)
        self.viz_canvas.get_tk_widget().pack(expand=True, fill='both')
        self.viz_ax = self.viz_fig.add_subplot(111)
        self.viz_ax.set_title("Visualization Output")
        self.viz_ax.grid(True, alpha=0.3)

    def viz_dataset(self):
        threading.Thread(target=self._viz_dataset, daemon=True).start()

    def _viz_dataset(self):
        try:
            from visualize import visualize_dataset_samples
            visualize_dataset_samples()
            messagebox.showinfo("Visualization", "Dataset samples visualization created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Dataset visualization failed: {e}")

    def viz_training(self):
        threading.Thread(target=self._viz_training, daemon=True).start()

    def _viz_training(self):
        try:
            from visualize import visualize_training_comparison
            visualize_training_comparison()
            messagebox.showinfo("Visualization", "Training progress visualization created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Training visualization failed: {e}")

    def viz_test(self):
        threading.Thread(target=self._viz_test, daemon=True).start()

    def _viz_test(self):
        try:
            from visualize import visualize_test_results
            visualize_test_results()
            messagebox.showinfo("Visualization", "Test results visualization created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Test results visualization failed: {e}")

    def viz_recon_comparison(self):
        threading.Thread(target=self._viz_recon_comparison, daemon=True).start()

    def _viz_recon_comparison(self):
        try:
            from visualize import visualize_autoencoder_comparison
            visualize_autoencoder_comparison()
            messagebox.showinfo("Visualization", "Reconstruction comparison created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Reconstruction comparison failed: {e}")

    def viz_feature_guidance(self):
        threading.Thread(target=self._viz_feature_guidance, daemon=True).start()

    def _viz_feature_guidance(self):
        try:
            from visualize import visualize_feature_guidance
            visualize_feature_guidance()
            messagebox.showinfo("Visualization", "Feature guidance visualization created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Feature guidance visualization failed: {e}")

    def viz_intermediate(self):
        threading.Thread(target=self._viz_intermediate, daemon=True).start()

    def _viz_intermediate(self):
        try:
            from visualize import visualize_intermediate_steps
            visualize_intermediate_steps()
            messagebox.showinfo("Visualization", "Intermediate steps visualization created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Intermediate steps visualization failed: {e}")

    def viz_comprehensive_report(self):
        threading.Thread(target=self._viz_comprehensive_report, daemon=True).start()

    def _viz_comprehensive_report(self):
        try:
            from visualize import create_comprehensive_report
            create_comprehensive_report()
            messagebox.showinfo("Visualization", "Comprehensive report created!")
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Comprehensive report failed: {e}")

    # Metrics Tab
    def create_metrics_tab(self):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Metrics")
        
        # Create a text widget for metrics display
        metrics_frame = ttk.Frame(tab)
        metrics_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        ttk.Label(metrics_frame, text="System Metrics and Status", font=('Arial', 12, 'bold')).pack(pady=10)
        
        self.metrics_text = tk.Text(metrics_frame, height=20, width=80, font=('Courier', 9))
        scrollbar = ttk.Scrollbar(metrics_frame, orient='vertical', command=self.metrics_text.yview)
        self.metrics_text.configure(yscrollcommand=scrollbar.set)
        
        self.metrics_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        ttk.Button(metrics_frame, text="Refresh Metrics", 
                  command=self.update_metrics_tab).pack(pady=10)
        
        self.update_metrics_tab()

    def update_metrics_tab(self):
        """Update the metrics tab with current system status."""
        self.metrics_text.config(state=tk.NORMAL)
        self.metrics_text.delete(1.0, tk.END)
        
        # System info
        metrics_text = "=== SYSTEM STATUS ===\n"
        metrics_text += f"Device: {self.device}\n"
        metrics_text += f"AutoEncoder: {'Loaded' if self.autoencoder else 'Not Loaded'}\n"
        metrics_text += f"Discriminator: {'Loaded' if self.discriminator else 'Not Loaded'}\n"
        metrics_text += f"Agents Loaded: {len(self.agents)} ({', '.join(self.agents.keys())})\n\n"
        
        # Model files
        metrics_text += "=== MODEL FILES ===\n"
        model_files = []
        if os.path.exists('models'):
            for file in os.listdir('models'):
                if file.endswith('.pth') or file.endswith('.csv'):
                    size = os.path.getsize(f'models/{file}') / 1024  # KB
                    model_files.append(f"{file} ({size:.1f} KB)")
        
        for file_info in sorted(model_files):
            metrics_text += f"{file_info}\n"
        
        # Recent results
        metrics_text += "\n=== RECENT RESULTS ===\n"
        if self.current_results:
            for key, value in self.current_results.items():
                metrics_text += f"{key}: {value}\n"
        else:
            metrics_text += "No recent inpainting results\n"
        
        # Test results summary
        metrics_text += "\n=== TEST RESULTS SUMMARY ===\n"
        if self.test_results:
            for mode, results in self.test_results.items():
                if 'psnrs' in results and results['psnrs']:
                    avg_psnr = np.mean(results['psnrs'])
                    avg_ssim = np.mean(results['ssims'])
                    metrics_text += f"{mode}: PSNR {avg_psnr:.2f} dB, SSIM {avg_ssim:.4f}\n"
        else:
            metrics_text += "No test results available\n"
        
        self.metrics_text.insert(tk.END, metrics_text)
        self.metrics_text.config(state=tk.DISABLED)

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        )
        if path:
            try:
                img = Image.open(path).convert('L')  # Convert to grayscale
                img = img.resize((28, 28), Image.Resampling.LANCZOS)
                self.current_image = np.array(img) / 255.0  # Normalize to [0,1]
                self.uploaded_image_path.set(os.path.basename(path))
                self.displayed_images['original'] = (self.current_image * 255).astype(np.uint8)
                self.view_type.set("original")
                self.update_display()
                messagebox.showinfo("Success", f"Image loaded: {os.path.basename(path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")

if __name__ == "__main__":
    # Create accent button style
    try:
        from ttkthemes import ThemedTk
        root = ThemedTk(theme="arc")
    except ImportError:
        root = tk.Tk()
    
    # Configure style for accent button
    style = ttk.Style()
    style.configure('Accent.TButton', foreground='white', background='#007acc')
    
    app = InpaintingUI(root)
    root.mainloop()






