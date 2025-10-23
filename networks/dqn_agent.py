
# """
# networks/dqn_agent.py

# Contains:
# - DuelingQNetwork: base dueling-Q conv network (image input).
# - FeatureAwareDuelingDQN: Dueling Double-DQN that conditions on AE features
#   and an optional guidance map. Stores AE features in replay and uses them
#   in the Q-network via concatenation + attention.

# Usage notes:
# - state tensors expected shape: (C, H, W) or numpy array convertible to that.
# - ae_features expected shape: (feature_dim,) or None.
# - feature_guidance_map expected shape: (1, H, W) or (H, W) or torch tensor with batch dim.
# """

# import random
# import numpy as np
# from collections import deque
# import torch
# import torch.nn as nn
# import torch.optim as optim


# # ----------------------------
# # Helper small modules
# # ----------------------------
# class SimpleAttention(nn.Module):
#     """Small MLP attention to produce gating scalar vector."""
#     def __init__(self, in_dim, hidden=128):
#         super().__init__()
#         self.att = nn.Sequential(
#             nn.Linear(in_dim, hidden),
#             nn.ReLU(),
#             nn.Linear(hidden, in_dim),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         # x: [B, D]
#         weights = self.att(x)  # [B, D] in (0,1)
#         return x * weights


# # ----------------------------
# # Dueling Q-network that can accept concatenated image features + ae vector
# # ----------------------------
# class FeatureFusionDuelingQNet(nn.Module):
#     """
#     Q-network that extracts conv features from image input (C,H,W),
#     fuses with ae_features (vector), and uses dueling streams to output Q-values.
#     """

#     def __init__(self, input_channels=2, ae_feature_dim=0, n_actions=3136):
#         super().__init__()
#         self.input_channels = input_channels
#         self.ae_feature_dim = ae_feature_dim

#         # Image feature extractor
#         self.feature_extractor = nn.Sequential(
#             nn.Conv2d(input_channels, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 14x14
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),

#             nn.AdaptiveAvgPool2d(1)  # -> [B, 128, 1, 1]
#         )

#         # compute flattened image feature dim
#         with torch.no_grad():
#             dummy = torch.zeros(1, input_channels, 28, 28)
#             feat_dim = self.feature_extractor(dummy).view(1, -1).shape[1]  # typically 128

#         # fusion dimension
#         fused_dim = feat_dim + (ae_feature_dim if ae_feature_dim is not None else 0)

#         # optional attention over fused features
#         self.fusion_attention = SimpleAttention(fused_dim, hidden=min(256, fused_dim))

#         # dueling streams
#         self.value_stream = nn.Sequential(
#             nn.Linear(fused_dim, 256),
#             nn.ReLU(),
#             nn.Linear(256, 1)
#         )
#         self.adv_stream = nn.Sequential(
#             nn.Linear(fused_dim, 256),
#             nn.ReLU(),
#             nn.Linear(256, n_actions)
#         )

#     def forward(self, image_tensor, ae_features=None):
#         """
#         image_tensor: [B, C, H, W]
#         ae_features: [B, D] or None
#         returns q_values [B, n_actions]
#         """
#         feat = self.feature_extractor(image_tensor)  # [B, F, 1, 1]
#         feat = feat.view(feat.size(0), -1)  # [B, F]

#         if ae_features is not None:
#             if ae_features.dim() == 1:
#                 ae_features = ae_features.unsqueeze(0)
#             ae_features = ae_features.to(feat.device).float()
#             fused = torch.cat([feat, ae_features], dim=1)
#         else:
#             fused = feat

#         # attention gating
#         fused = self.fusion_attention(fused)

#         value = self.value_stream(fused)               # [B,1]
#         adv   = self.adv_stream(fused)                 # [B, n_actions]
#         q = value + (adv - adv.mean(dim=1, keepdim=True))
#         return q


# # ----------------------------
# # Feature-aware Dueling DQN Agent
# # ----------------------------
# class FeatureAwareDuelingDQN:
#     """
#     DQN agent that supports conditioning on AE feature vectors and optional
#     guidance maps (which are concatenated as an extra channel to the image).
#     """

#     def __init__(
#         self,
#         state_shape,         # tuple (C, H, W) where C=2 normally (image,mask) or 3 if guidance included
#         action_dim,
#         device=torch.device("cpu"),
#         ae_feature_dim=0,    # e.g., 256 if using autoencoder's projected features
#         gamma=0.95,
#         lr=1e-4,
#         batch_size=32,
#         memory_size=20000,
#         epsilon_start=1.0,
#         epsilon_min=0.01,
#         epsilon_decay=0.995,
#         target_update_freq=1000
#     ):
#         self.device = device
#         self.state_shape = state_shape
#         self.action_dim = action_dim
#         self.ae_feature_dim = ae_feature_dim
#         self.gamma = gamma
#         self.batch_size = batch_size
#         self.memory = deque(maxlen=memory_size)

#         # exploration
#         self.epsilon = epsilon_start
#         self.epsilon_min = epsilon_min
#         self.epsilon_decay = epsilon_decay

#         # networks
#         input_channels = state_shape[0]
#         self.policy_net = FeatureFusionDuelingQNet(input_channels, ae_feature_dim, action_dim).to(device)
#         self.target_net = FeatureFusionDuelingQNet(input_channels, ae_feature_dim, action_dim).to(device)
#         self.target_net.load_state_dict(self.policy_net.state_dict())
#         self.target_net.eval()

#         self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
#         self.loss_fn = nn.SmoothL1Loss()

#         self.learning_steps = 0
#         self.target_update_freq = target_update_freq

#     # ---------------------------------
#     # Replay buffer stores optional ae features & guidance flag
#     # Stored tuple: (state_np, action, reward, next_state_np, done, ae_feat_array_or_None)
#     # ---------------------------------
#     def store_transition(self, state, action, reward, next_state, done, ae_features=None):
#         """
#         state, next_state: numpy arrays (C,H,W) or tensors convertible to that
#         ae_features: numpy array (D,) or None
#         """
#         # convert ae_features to numpy if tensor
#         ae_np = None
#         if ae_features is not None:
#             if isinstance(ae_features, torch.Tensor):
#                 ae_np = ae_features.detach().cpu().numpy()
#             else:
#                 ae_np = np.array(ae_features, dtype=np.float32)
#         self.memory.append((state, int(action), float(reward), next_state, bool(done), ae_np))

#     # ---------------------------------
#     # Action selection: accepts optional ae_features and feature_guidance_map
#     # ---------------------------------
#     def select_action(self, state, ae_features=None):
#         """
#         state: numpy (C,H,W) or torch tensor (C,H,W)
#         ae_features: numpy or torch vector or None
#         """
#         if random.random() < self.epsilon:
#             return random.randrange(self.action_dim)

#         # prepare tensors
#         if not isinstance(state, torch.Tensor):
#             state_t = torch.tensor(np.array(state), dtype=torch.float32, device=self.device).unsqueeze(0)
#         else:
#             state_t = state.to(self.device).unsqueeze(0).float()

#         ae_t = None
#         if ae_features is not None:
#             ae_np = ae_features.detach().cpu().numpy() if isinstance(ae_features, torch.Tensor) else np.array(ae_features)
#             ae_t = torch.tensor(ae_np, dtype=torch.float32, device=self.device)
#             if ae_t.dim() == 1:
#                 ae_t = ae_t.unsqueeze(0)

#         with torch.no_grad():
#             qvals = self.policy_net(state_t, ae_t)  # [1, action_dim]
#             action = int(torch.argmax(qvals, dim=1).item())
#         return action

#     # ---------------------------------
#     # Sampling & learning
#     # ---------------------------------
#     def _sample_batch(self):
#         batch = random.sample(self.memory, self.batch_size)
#         states, actions, rewards, next_states, dones, ae_feats = zip(*batch)

#         # convert to tensors
#         states_t = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
#         next_states_t = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
#         actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
#         rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
#         dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

#         # AE features: build tensor [B, D] or None
#         ae_feats_t = None
#         if ae_feats[0] is not None:
#             ae_array = np.stack([ (af if af is not None else np.zeros(self.ae_feature_dim, dtype=np.float32)) for af in ae_feats ], axis=0)
#             ae_feats_t = torch.tensor(ae_array, dtype=torch.float32, device=self.device)

#         return states_t, actions_t, rewards_t, next_states_t, dones_t, ae_feats_t

#     def learn(self):
#         """Perform one learning step (Double DQN)."""
#         if len(self.memory) < self.batch_size:
#             return None

#         states_t, actions_t, rewards_t, next_states_t, dones_t, ae_feats_t = self._sample_batch()

#         # Current Q-values
#         q_curr = self.policy_net(states_t, ae_feats_t).gather(1, actions_t)  # [B,1]

#         # Double DQN target: online chooses action, target evaluates
#         with torch.no_grad():
#             next_actions = self.policy_net(next_states_t, ae_feats_t).argmax(dim=1, keepdim=True)  # [B,1]
#             next_q = self.target_net(next_states_t, ae_feats_t).gather(1, next_actions)  # [B,1]
#             q_target = rewards_t + (1.0 - dones_t) * self.gamma * next_q

#         loss = self.loss_fn(q_curr, q_target)

#         self.optimizer.zero_grad()
#         loss.backward()
#         nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
#         self.optimizer.step()

#         self.learning_steps += 1
#         if self.learning_steps % self.target_update_freq == 0:
#             self.target_net.load_state_dict(self.policy_net.state_dict())

#         # epsilon decay
#         self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

#         return loss.item()

#     # ---------------------------------
#     # Evaluation (deterministic)
#     # If agent was created with an autoencoder elsewhere, you can pass envs that provide guidance/ae features.
#     # ---------------------------------
#     def evaluate(self, envs, autoencoder=None, episodes=5):
#         """
#         envs: list of InpaintingEnv instances (or a single env)
#         autoencoder: optional AutoEncoder (to compute ae_features if needed)
#         """
#         prev_eps = self.epsilon
#         self.epsilon = 0.0
#         if not isinstance(envs, (list, tuple)):
#             envs = [envs]

#         results = []
#         for env in envs:
#             s = env.reset()
#             done = False
#             total_reward = 0.0

#             while not done:
#                 # Try to gather ae_features for this state if autoencoder provided
#                 ae_feat = None
#                 # prefer to compute ae_features using autoencoder.forward on the state if available
#                 if autoencoder is not None:
#                     try:
#                         st_t = torch.tensor(np.array(s), dtype=torch.float32, device=self.device).unsqueeze(0)
#                         # if state includes guidance channel, autoencoder expected input shape maybe (1,2,28,28); adapt as needed
#                         with torch.no_grad():
#                             recon, features, _ = autoencoder.forward(st_t)
#                             # `features` might be a vector or dict; attempt to extract final_features or flatten high_level
#                             if isinstance(features, torch.Tensor):
#                                 ae_feat = features.view(-1).detach().cpu().numpy()
#                             elif isinstance(features, dict):
#                                 # prefer 'attention_map' or 'high_level' fused into a vector: try 'reconstruction' not present; attempt 'high_level' -> avgpool
#                                 if 'high_level' in features:
#                                     ae_feat = features['high_level'].detach().cpu().numpy().reshape(-1)
#                                 else:
#                                     # fallback: projection layer may exist in AutoEncoder's forward; otherwise None
#                                     ae_feat = None
#                     except Exception:
#                         ae_feat = None

#                 # If env supports get_state_with_guidance, use it to include guidance channel in state input
#                 try:
#                     s_input_t = env.get_state_with_guidance()  # returns torch tensor [1,C,H,W]
#                     s_input = s_input_t.squeeze(0).cpu().numpy()
#                 except Exception:
#                     s_input = s

#                 a = self.select_action(s_input, ae_features=ae_feat)
#                 s_next, r, done, _ = env.step(a)
#                 s = s_next
#                 total_reward += r

#             metrics = env.get_current_metrics()
#             metrics["total_reward"] = total_reward
#             results.append(metrics)

#         self.epsilon = prev_eps
#         # aggregate
#         keys = list(results[0].keys())
#         avg = {k: float(np.mean([r[k] for r in results])) for k in keys}
#         return avg

#     # ---------------------------------
#     # Save / load
#     # ---------------------------------
#     def save(self, path):
#         torch.save({
#             "policy_state": self.policy_net.state_dict(),
#             "target_state": self.target_net.state_dict(),
#             "optimizer": self.optimizer.state_dict(),
#             "epsilon": self.epsilon,
#             "learning_steps": self.learning_steps
#         }, path)

#     def load(self, path):
#         ckpt = torch.load(path, map_location=self.device)
#         if "policy_state" in ckpt:
#             self.policy_net.load_state_dict(ckpt["policy_state"])
#         if "target_state" in ckpt:
#             self.target_net.load_state_dict(ckpt["target_state"])
#         if "optimizer" in ckpt:
#             try:
#                 self.optimizer.load_state_dict(ckpt["optimizer"])
#             except Exception:
#                 pass
#         self.epsilon = ckpt.get("epsilon", self.epsilon)
#         self.learning_steps = ckpt.get("learning_steps", self.learning_steps)
#         print(f"[DQN] Loaded checkpoint from {path}")

#     def get_memory_size(self):
#         return len(self.memory)



import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import numpy as np
from collections import deque

# ---------------------------
# Feature-Aware Dueling DQN
# ---------------------------
class FeatureAwareDuelingDQN(nn.Module):
    """
    Enhanced Dueling DQN with feature conditioning
    """
    def __init__(self, input_channels=2, action_dim=28*28*2, ae_feature_dim=256):
        super(FeatureAwareDuelingDQN, self).__init__()
        
        self.ae_feature_dim = ae_feature_dim
        
        # Multi-scale feature extractor for state
        self.state_feature_extractor = nn.Sequential(
            # High-resolution path
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Medium-resolution path  
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Low-resolution path
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Calculate state feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, 28, 28)
            state_features = self.state_feature_extractor(dummy_input)
            self.state_feature_dim = state_features.view(1, -1).size(1)
        
        # Total feature dimension includes both state and AE features
        self.total_feature_dim = self.state_feature_dim + ae_feature_dim
        
        print(f"State feature dim: {self.state_feature_dim}, AE feature dim: {ae_feature_dim}, Total: {self.total_feature_dim}")
        
        # Feature-aware attention
        self.feature_attention = nn.Sequential(
            nn.Linear(self.total_feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.total_feature_dim),
            nn.Sigmoid()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(self.total_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(self.total_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
    
    def forward(self, x, ae_features=None, feature_guidance_map=None):
        batch_size = x.size(0)
        
        # Extract state features
        state_features = self.state_feature_extractor(x)
        state_features = state_features.view(batch_size, -1)
        
        # Combine with AE features
        if ae_features is not None:
            # Ensure AE features have the correct shape
            if ae_features.dim() == 1:
                ae_features = ae_features.unsqueeze(0)
            if ae_features.size(0) != batch_size:
                ae_features = ae_features.expand(batch_size, -1)
            
            # Handle different AE feature sizes by padding or projection
            if ae_features.size(1) != self.ae_feature_dim:
                if ae_features.size(1) < self.ae_feature_dim:
                    # Pad with zeros if smaller
                    padding = torch.zeros(batch_size, self.ae_feature_dim - ae_features.size(1), 
                                        device=ae_features.device)
                    ae_features = torch.cat([ae_features, padding], dim=1)
                else:
                    # Truncate if larger (shouldn't happen but just in case)
                    ae_features = ae_features[:, :self.ae_feature_dim]
                    
            combined_features = torch.cat([state_features, ae_features], dim=1)
        else:
            # If no AE features, use zeros
            if self.ae_feature_dim > 0:
                ae_zeros = torch.zeros(batch_size, self.ae_feature_dim, device=x.device)
                combined_features = torch.cat([state_features, ae_zeros], dim=1)
            else:
                combined_features = state_features
        
        # Verify combined features have the expected dimension
        if combined_features.size(1) != self.total_feature_dim:
            raise ValueError(f"Combined features dimension mismatch: expected {self.total_feature_dim}, got {combined_features.size(1)}")
        
        # Apply feature attention
        attention_weights = self.feature_attention(combined_features)
        attended_features = combined_features * attention_weights
        
        # Dueling architecture
        value = self.value_stream(attended_features)
        advantages = self.advantage_stream(attended_features)
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        
        # Apply feature guidance if available
        if feature_guidance_map is not None:
            guidance_flat = feature_guidance_map.view(feature_guidance_map.size(0), -1)
            if guidance_flat.size(1) != q_values.size(1):
                guidance_flat = guidance_flat.mean(dim=1, keepdim=True).expand(-1, q_values.size(1))
            q_values = q_values * (1 + 0.3 * guidance_flat)
        
        return q_values

# ---------------------------
# Standard Dueling DQN
# ---------------------------
class DuelingDQN(nn.Module):
    """
    Standard Dueling DQN
    """
    def __init__(self, input_channels=2, action_dim=28*28*2, ae_latent_dim=256):
        super(DuelingDQN, self).__init__()
        
        self.ae_latent_dim = ae_latent_dim
        
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Calculate feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, 28, 28)
            features = self.feature_extractor(dummy_input)
            self.state_feature_dim = features.view(1, -1).size(1)
        
        self.total_feature_dim = self.state_feature_dim + ae_latent_dim
        
        print(f"DuelingDQN - State feature dim: {self.state_feature_dim}, AE latent dim: {ae_latent_dim}, Total: {self.total_feature_dim}")
        
        self.value_stream = nn.Sequential(
            nn.Linear(self.total_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(self.total_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
    
    def forward(self, x, ae_features=None):
        batch_size = x.size(0)
        
        state_features = self.feature_extractor(x)
        state_features = state_features.view(batch_size, -1)
        
        if ae_features is not None:
            # Ensure AE features have the correct shape
            if ae_features.dim() == 1:
                ae_features = ae_features.unsqueeze(0)
            if ae_features.size(0) != batch_size:
                ae_features = ae_features.expand(batch_size, -1)
            
            # Handle different AE feature sizes by padding or projection
            if ae_features.size(1) != self.ae_latent_dim:
                if ae_features.size(1) < self.ae_latent_dim:
                    # Pad with zeros if smaller
                    padding = torch.zeros(batch_size, self.ae_latent_dim - ae_features.size(1), 
                                        device=ae_features.device)
                    ae_features = torch.cat([ae_features, padding], dim=1)
                else:
                    # Truncate if larger (shouldn't happen but just in case)
                    ae_features = ae_features[:, :self.ae_latent_dim]
                    
            combined_features = torch.cat([state_features, ae_features], dim=1)
        else:
            if self.ae_latent_dim > 0:
                ae_zeros = torch.zeros(batch_size, self.ae_latent_dim, device=x.device)
                combined_features = torch.cat([state_features, ae_zeros], dim=1)
            else:
                combined_features = state_features
        
        value = self.value_stream(combined_features)
        advantages = self.advantage_stream(combined_features)
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values

# ---------------------------
# Feature-Aware DQN Agent
# ---------------------------
class FeatureAwareDQNAgent:
    def __init__(self, action_size, ae=None, learning_rate=1e-4, gamma=0.95, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.998, batch_size=32,
                 memory_size=20000, target_update_freq=1000, device=torch.device("cpu")):
        
        self.action_size = action_size
        self.device = device
        self.autoencoder = ae
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.feature_guidance_strength = 0.3
        
        # Dynamically determine AE feature dimension
        ae_feature_dim = 0
        if ae is not None:
            # Test the AE to get actual feature size
            with torch.no_grad():
                try:
                    dummy_input = torch.zeros(1, 1, 28, 28).to(device)
                    _, features, _ = ae(dummy_input)
                    final_features = features.get('final_features', None)
                    if final_features is not None:
                        ae_feature_dim = final_features.shape[1]  # Get actual feature size
                        print(f"[INFO] AutoEncoder feature dimension detected: {ae_feature_dim}")
                    else:
                        # Fallback to default if no final_features found
                        ae_feature_dim = 256
                        print(f"[WARN] Could not detect AE feature dimension, using default: {ae_feature_dim}")
                except Exception as e:
                    print(f"[WARN] Failed to detect AE feature dimension: {e}, using default 256")
                    ae_feature_dim = 256
        else:
            ae_feature_dim = 0
        
        self.ae_feature_dim = ae_feature_dim  # Store for later use
        
        self.online_network = FeatureAwareDuelingDQN(action_dim=action_size, ae_feature_dim=ae_feature_dim).to(device)
        self.target_network = FeatureAwareDuelingDQN(action_dim=action_size, ae_feature_dim=ae_feature_dim).to(device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.loss_function = nn.SmoothL1Loss()
        self.memory = deque(maxlen=memory_size)
        self.learning_steps = 0
        self.high_intensity_indices = []
        self.feature_priority = 0.7
        self.intensity_priority = 0.6

    def get_feature_priority_actions(self, feature_guidance, available_actions):
        if feature_guidance is None or 'feature_guidance_map' not in feature_guidance:
            return []
        guidance_map = feature_guidance['feature_guidance_map']
        if torch.is_tensor(guidance_map):
            guidance_map = guidance_map.cpu().numpy()
        if guidance_map.ndim > 2:
            guidance_map = np.mean(guidance_map, axis=0)
        if guidance_map.size == 784:
            guidance_map = guidance_map.reshape(28, 28)
        threshold = np.percentile(guidance_map, 70)
        feature_priority_actions = []
        for action in available_actions:
            pixel_pos = action // 2  # ACTION_DIMENSIONS = 2
            # Ensure pixel_pos is within bounds
            if pixel_pos >= 784:  # 28*28 = 784
                continue
            row, col = divmod(pixel_pos, 28)
            if 0 <= row < 28 and 0 <= col < 28:
                if guidance_map[row, col] > threshold:
                    feature_priority_actions.append(action)
        return feature_priority_actions

    def act(self, state, available_actions=None, ae_features=None, feature_guidance=None):
        if available_actions is None or len(available_actions) == 0:
            return random.randint(0, self.action_size - 1)
        if random.random() <= self.epsilon:
            return self._feature_aware_explore(available_actions, feature_guidance)
        else:
            return self._feature_aware_exploit(state, available_actions, ae_features, feature_guidance)

    def _feature_aware_explore(self, available_actions, feature_guidance):
        # Ensure available_actions is not empty
        if not available_actions:
            return random.randint(0, self.action_size - 1)

        feature_actions = self.get_feature_priority_actions(feature_guidance, available_actions)
        rand_val = random.random()

        if feature_actions and rand_val < self.feature_priority:
            return random.choice(feature_actions)
        elif self.high_intensity_indices and rand_val < self.intensity_priority:
            high_intensity_actions = []
            for pixel_pos in self.high_intensity_indices:
                # This is correct for 2 actions
                for i in range(2):  # ACTION_DIMENSIONS = 2
                    action = pixel_pos * 2 + i  # ACTION_DIMENSIONS = 2
                    if action < self.action_size:  # Bound check
                        high_intensity_actions.append(action)
            valid_actions = [a for a in high_intensity_actions if a in available_actions]
            if valid_actions:
                return random.choice(valid_actions)

        # Fallback to random choice from available_actions
        return random.choice(available_actions)
        
    def _feature_aware_exploit(self, state, available_actions, ae_features, feature_guidance):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Prepare AE features tensor
        ae_features_tensor = None
        if ae_features is not None:
            ae_features_tensor = torch.FloatTensor(ae_features).to(self.device)
            if ae_features_tensor.dim() == 1:
                ae_features_tensor = ae_features_tensor.unsqueeze(0)
        
        # Prepare feature guidance map
        feature_guidance_map = None
        if feature_guidance is not None and 'feature_guidance_map' in feature_guidance:
            guidance_map = feature_guidance['feature_guidance_map']
            if isinstance(guidance_map, np.ndarray):
                guidance_map = torch.FloatTensor(guidance_map)
            if guidance_map.dim() == 1 and guidance_map.numel() == 784:
                feature_guidance_map = guidance_map.view(1, 1, 28, 28).to(self.device)
            elif guidance_map.dim() == 2:
                feature_guidance_map = guidance_map.unsqueeze(0).unsqueeze(0).to(self.device)
            elif guidance_map.dim() == 3:
                feature_guidance_map = guidance_map.mean(0).unsqueeze(0).unsqueeze(0).to(self.device)
                
        with torch.no_grad():
            q_values = self.online_network(state_tensor, ae_features_tensor, feature_guidance_map)
            if available_actions is not None and len(available_actions) > 0:
                mask = torch.full_like(q_values, -1e9)
                mask[0, available_actions] = 0
                q_values = q_values + mask
            return int(q_values.argmax().item())

    def remember(self, state, action, reward, next_state, done, ae_features=None, next_ae_features=None, feature_guidance=None):
        # Validate action is within bounds
        if action >= self.action_size:
            print(f"[WARN] Invalid action {action} exceeds action size {self.action_size}, skipping")
            return

        ae_features_list = ae_features.tolist() if ae_features is not None else None
        next_ae_features_list = next_ae_features.tolist() if next_ae_features is not None else None
        feature_guidance_list = feature_guidance if feature_guidance is not None else None
        self.memory.append((state, action, reward, next_state, done, ae_features_list, next_ae_features_list, feature_guidance_list))
        
    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0
            
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones, ae_features_list, next_ae_features_list, _ = zip(*batch)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_tensor = torch.BoolTensor(dones).to(self.device)
        
        # Prepare AE features
        ae_features_tensor = None
        next_ae_features_tensor = None
        
        if self.autoencoder is not None and ae_features_list[0] is not None:
            ae_features_array, next_ae_features_array = [], []
            for ae_feat, next_ae_feat in zip(ae_features_list, next_ae_features_list):
                # Use detected feature dimension instead of hardcoded 256
                ae_features_array.append(np.array(ae_feat if ae_feat is not None else np.zeros(self.ae_feature_dim), dtype=np.float32))
                next_ae_features_array.append(np.array(next_ae_feat if next_ae_feat is not None else np.zeros(self.ae_feature_dim), dtype=np.float32))
            
            ae_features_tensor = torch.FloatTensor(np.array(ae_features_array)).to(self.device)
            next_ae_features_tensor = torch.FloatTensor(np.array(next_ae_features_array)).to(self.device)
            
            # Ensure correct shape
            if ae_features_tensor.dim() == 1:
                ae_features_tensor = ae_features_tensor.unsqueeze(0)
            if next_ae_features_tensor.dim() == 1:
                next_ae_features_tensor = next_ae_features_tensor.unsqueeze(0)
        
        # Double DQN update
        with torch.no_grad():
            next_online_q = self.online_network(next_states_tensor, next_ae_features_tensor)
            next_actions = next_online_q.argmax(dim=1)
            next_target_q = self.target_network(next_states_tensor, next_ae_features_tensor)
            next_q_values = next_target_q.gather(1, next_actions.unsqueeze(1)).squeeze()
            target_q_values = rewards_tensor + (~dones_tensor).float() * self.gamma * next_q_values
            
        current_q_values = self.online_network(states_tensor, ae_features_tensor)
        current_q_values = current_q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze()
        
        loss = self.loss_function(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), 1.0)
        self.optimizer.step()
        
        self.learning_steps += 1
        if self.learning_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
            
        return loss.item()

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        torch.save({
            'online_state_dict': self.online_network.state_dict(),
            'target_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'learning_steps': self.learning_steps,
            'ae_feature_dim': self.ae_feature_dim  # Save detected feature dimension
        }, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_network.load_state_dict(checkpoint['online_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.learning_steps = checkpoint['learning_steps']
        # Load saved feature dimension if available
        if 'ae_feature_dim' in checkpoint:
            self.ae_feature_dim = checkpoint['ae_feature_dim']

    def set_high_intensity_pixels(self, pixel_indices):
        self.high_intensity_indices = pixel_indices

    def get_epsilon(self):
        return self.epsilon

    def update_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def get_memory_size(self):
        return len(self.memory)

# ---------------------------
# Standard DQN Agent
# ---------------------------
class DQNAgent:
    """
    Legacy DQN agent
    """
    def __init__(self, action_size, ae=None, learning_rate=1e-4, gamma=0.95, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.998, batch_size=32,
                 memory_size=20000, target_update_freq=1000, device=torch.device("cpu")):
        
        self.action_size = action_size
        self.device = device
        self.autoencoder = ae
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Dynamically determine AE feature dimension
        ae_latent_dim = 0
        if ae is not None:
            # Test the AE to get actual feature size
            with torch.no_grad():
                try:
                    dummy_input = torch.zeros(1, 1, 28, 28).to(device)
                    _, features, _ = ae(dummy_input)
                    final_features = features.get('final_features', None)
                    if final_features is not None:
                        ae_latent_dim = final_features.shape[1]  # Get actual feature size
                        print(f"[INFO] AutoEncoder feature dimension detected: {ae_latent_dim}")
                    else:
                        # Fallback to default if no final_features found
                        ae_latent_dim = 256
                        print(f"[WARN] Could not detect AE feature dimension, using default: {ae_latent_dim}")
                except Exception as e:
                    print(f"[WARN] Failed to detect AE feature dimension: {e}, using default 256")
                    ae_latent_dim = 256
        else:
            ae_latent_dim = 0
        
        self.ae_latent_dim = ae_latent_dim  # Store for later use
        
        self.online_network = DuelingDQN(action_dim=action_size, ae_latent_dim=ae_latent_dim).to(device)
        self.target_network = DuelingDQN(action_dim=action_size, ae_latent_dim=ae_latent_dim).to(device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.loss_function = nn.SmoothL1Loss()
        self.memory = deque(maxlen=memory_size)
        self.learning_steps = 0
        self.high_intensity_indices = []
        self.intensity_priority = 0.7

    def act(self, state, available_actions=None, ae_features=None):
        if random.random() <= self.epsilon:
            return self._explore(available_actions)
        else:
            return self._exploit(state, available_actions, ae_features)

    def _explore(self, available_actions):
        if available_actions is not None and len(available_actions) > 0:
            return random.choice(available_actions)
        
        if self.high_intensity_indices and random.random() < self.intensity_priority:
            high_intensity_actions = []
            for pixel_pos in self.high_intensity_indices:
                high_intensity_actions.extend([
                    pixel_pos * 2 + intensity for intensity in range(2)  # Fixed to 2 actions
                ])
            valid_high_actions = [a for a in high_intensity_actions if a in available_actions] if available_actions else high_intensity_actions
            if valid_high_actions:
                return random.choice(valid_high_actions)
        
        return random.randint(0, self.action_size - 1)

    def _exploit(self, state, available_actions, ae_features):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        ae_features_tensor = None
        if ae_features is not None:
            ae_features_tensor = torch.FloatTensor(ae_features).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_network(state_tensor, ae_features_tensor)
            
            if available_actions is not None and len(available_actions) > 0:
                mask = torch.full_like(q_values, -1e9)
                mask[0, available_actions] = 0
                q_values = q_values + mask
                
            return int(q_values.argmax().item())

    def remember(self, state, action, reward, next_state, done, ae_features=None, next_ae_features=None):
        # Validate action is within bounds
        if action >= self.action_size:
            print(f"[WARN] Invalid action {action} exceeds action size {self.action_size}, skipping")
            return
            
        ae_features_list = ae_features.tolist() if ae_features is not None else None
        next_ae_features_list = next_ae_features.tolist() if next_ae_features is not None else None
        
        self.memory.append((state, action, reward, next_state, done, ae_features_list, next_ae_features_list))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones, ae_features_list, next_ae_features_list = zip(*batch)
        
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_tensor = torch.BoolTensor(dones).to(self.device)
        
        ae_features_tensor = None
        next_ae_features_tensor = None
        
        if ae_features_list[0] is not None:
            ae_features_array = []
            next_ae_features_array = []
            
            for ae_feat, next_ae_feat in zip(ae_features_list, next_ae_features_list):
                # Use detected feature dimension instead of hardcoded 256
                if ae_feat is not None:
                    ae_features_array.append(np.array(ae_feat, dtype=np.float32))
                else:
                    ae_features_array.append(np.zeros(self.ae_latent_dim, dtype=np.float32))
                
                if next_ae_feat is not None:
                    next_ae_features_array.append(np.array(next_ae_feat, dtype=np.float32))
                else:
                    next_ae_features_array.append(np.zeros(self.ae_latent_dim, dtype=np.float32))
            
            ae_features_tensor = torch.FloatTensor(np.array(ae_features_array)).to(self.device)
            next_ae_features_tensor = torch.FloatTensor(np.array(next_ae_features_array)).to(self.device)

        with torch.no_grad():
            next_online_q = self.online_network(next_states_tensor, next_ae_features_tensor)
            next_actions = next_online_q.argmax(dim=1)
            
            next_target_q = self.target_network(next_states_tensor, next_ae_features_tensor)
            next_q_values = next_target_q.gather(1, next_actions.unsqueeze(1)).squeeze()
            
            target_q_values = rewards_tensor + (~dones_tensor).float() * self.gamma * next_q_values

        current_q_values = self.online_network(states_tensor, ae_features_tensor)
        current_q_values = current_q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze()

        loss = self.loss_function(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), 1.0)
        self.optimizer.step()
        
        self.learning_steps += 1
        if self.learning_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        
        return loss.item()

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        torch.save({
            'online_state_dict': self.online_network.state_dict(),
            'target_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'learning_steps': self.learning_steps,
            'ae_latent_dim': self.ae_latent_dim  # Save detected feature dimension
        }, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_network.load_state_dict(checkpoint['online_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.learning_steps = checkpoint['learning_steps']
        # Load saved feature dimension if available
        if 'ae_latent_dim' in checkpoint:
            self.ae_latent_dim = checkpoint['ae_latent_dim']

    def set_high_intensity_pixels(self, pixel_indices):
        self.high_intensity_indices = pixel_indices

    def get_epsilon(self):
        return self.epsilon

    def update_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())

    def get_memory_size(self):
        return len(self.memory)
    

# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torch.nn.functional as F
# import random
# import numpy as np
# from collections import deque

# # ---------------------------
# # Feature-Aware Dueling DQN
# # ---------------------------
# class FeatureAwareDuelingDQN(nn.Module):
#     """
#     Enhanced Dueling DQN with feature conditioning
#     """
#     def __init__(self, input_channels=2, action_dim=28*28*2, ae_feature_dim=256):
#         super(FeatureAwareDuelingDQN, self).__init__()
        
#         self.ae_feature_dim = ae_feature_dim
        
#         # Multi-scale feature extractor for state
#         self.state_feature_extractor = nn.Sequential(
#             # High-resolution path
#             nn.Conv2d(input_channels, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
            
#             # Medium-resolution path  
#             nn.Conv2d(64, 128, 3, stride=2, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
            
#             # Low-resolution path
#             nn.Conv2d(128, 256, 3, stride=2, padding=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),
#             nn.AdaptiveAvgPool2d(1)
#         )
        
#         # Calculate state feature dimension dynamically
#         with torch.no_grad():
#             dummy_input = torch.zeros(1, input_channels, 28, 28)
#             state_features = self.state_feature_extractor(dummy_input)
#             self.state_feature_dim = state_features.view(1, -1).size(1)
        
#         # Total feature dimension includes both state and AE features
#         self.total_feature_dim = self.state_feature_dim + ae_feature_dim
        
#         print(f"State feature dim: {self.state_feature_dim}, AE feature dim: {ae_feature_dim}, Total: {self.total_feature_dim}")
        
#         # Feature-aware attention
#         self.feature_attention = nn.Sequential(
#             nn.Linear(self.total_feature_dim, 256),
#             nn.ReLU(),
#             nn.Linear(256, self.total_feature_dim),
#             nn.Sigmoid()
#         )
        
#         # Value stream
#         self.value_stream = nn.Sequential(
#             nn.Linear(self.total_feature_dim, 512),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, 1)
#         )
        
#         # Advantage stream
#         self.advantage_stream = nn.Sequential(
#             nn.Linear(self.total_feature_dim, 512),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, action_dim)
#         )
    
#     def forward(self, x, ae_features=None, feature_guidance_map=None):
#         batch_size = x.size(0)
        
#         # Extract state features
#         state_features = self.state_feature_extractor(x)
#         state_features = state_features.view(batch_size, -1)
        
#         # Combine with AE features
#         if ae_features is not None:
#             # Ensure AE features have the correct shape
#             if ae_features.dim() == 1:
#                 ae_features = ae_features.unsqueeze(0)
#             if ae_features.size(0) != batch_size:
#                 ae_features = ae_features.expand(batch_size, -1)
#             if ae_features.size(1) != self.ae_feature_dim:
#                 raise ValueError(f"Expected AE features of size {self.ae_feature_dim}, got {ae_features.size(1)}")
                
#             combined_features = torch.cat([state_features, ae_features], dim=1)
#         else:
#             # If no AE features, use zeros
#             if self.ae_feature_dim > 0:
#                 ae_zeros = torch.zeros(batch_size, self.ae_feature_dim, device=x.device)
#                 combined_features = torch.cat([state_features, ae_zeros], dim=1)
#             else:
#                 combined_features = state_features
        
#         # Verify combined features have the expected dimension
#         if combined_features.size(1) != self.total_feature_dim:
#             raise ValueError(f"Combined features dimension mismatch: expected {self.total_feature_dim}, got {combined_features.size(1)}")
        
#         # Apply feature attention
#         attention_weights = self.feature_attention(combined_features)
#         attended_features = combined_features * attention_weights
        
#         # Dueling architecture
#         value = self.value_stream(attended_features)
#         advantages = self.advantage_stream(attended_features)
#         q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        
#         # Apply feature guidance if available
#         if feature_guidance_map is not None:
#             guidance_flat = feature_guidance_map.view(feature_guidance_map.size(0), -1)
#             if guidance_flat.size(1) != q_values.size(1):
#                 guidance_flat = guidance_flat.mean(dim=1, keepdim=True).expand(-1, q_values.size(1))
#             q_values = q_values * (1 + 0.3 * guidance_flat)
        
#         return q_values

# # ---------------------------
# # Standard Dueling DQN
# # ---------------------------
# class DuelingDQN(nn.Module):
#     """
#     Standard Dueling DQN
#     """
#     def __init__(self, input_channels=2, action_dim=28*28*2, ae_latent_dim=256):
#         super(DuelingDQN, self).__init__()
        
#         self.ae_latent_dim = ae_latent_dim
        
#         self.feature_extractor = nn.Sequential(
#             nn.Conv2d(input_channels, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 64, 3, padding=1),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
            
#             nn.Conv2d(64, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),
            
#             nn.Conv2d(128, 256, 3, padding=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),
#             nn.AdaptiveAvgPool2d(1)
#         )
        
#         # Calculate feature dimension dynamically
#         with torch.no_grad():
#             dummy_input = torch.zeros(1, input_channels, 28, 28)
#             features = self.feature_extractor(dummy_input)
#             self.state_feature_dim = features.view(1, -1).size(1)
        
#         self.total_feature_dim = self.state_feature_dim + ae_latent_dim
        
#         print(f"DuelingDQN - State feature dim: {self.state_feature_dim}, AE latent dim: {ae_latent_dim}, Total: {self.total_feature_dim}")
        
#         self.value_stream = nn.Sequential(
#             nn.Linear(self.total_feature_dim, 512),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, 1)
#         )
        
#         self.advantage_stream = nn.Sequential(
#             nn.Linear(self.total_feature_dim, 512),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, action_dim)
#         )
    
#     def forward(self, x, ae_features=None):
#         batch_size = x.size(0)
        
#         state_features = self.feature_extractor(x)
#         state_features = state_features.view(batch_size, -1)
        
#         if ae_features is not None:
#             # Ensure AE features have the correct shape
#             if ae_features.dim() == 1:
#                 ae_features = ae_features.unsqueeze(0)
#             if ae_features.size(0) != batch_size:
#                 ae_features = ae_features.expand(batch_size, -1)
#             if ae_features.size(1) != self.ae_latent_dim:
#                 raise ValueError(f"Expected AE features of size {self.ae_latent_dim}, got {ae_features.size(1)}")
                
#             combined_features = torch.cat([state_features, ae_features], dim=1)
#         else:
#             if self.ae_latent_dim > 0:
#                 ae_zeros = torch.zeros(batch_size, self.ae_latent_dim, device=x.device)
#                 combined_features = torch.cat([state_features, ae_zeros], dim=1)
#             else:
#                 combined_features = state_features
        
#         value = self.value_stream(combined_features)
#         advantages = self.advantage_stream(combined_features)
#         q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
#         return q_values

# # ---------------------------
# # Feature-Aware DQN Agent
# # ---------------------------
# class FeatureAwareDQNAgent:
#     def __init__(self, action_size, ae=None, learning_rate=1e-4, gamma=0.95, 
#                  epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.998, batch_size=32,
#                  memory_size=20000, target_update_freq=1000, device=torch.device("cpu")):
        
#         self.action_size = action_size
#         self.device = device
#         self.autoencoder = ae
#         self.gamma = gamma
#         self.epsilon = epsilon
#         self.epsilon_min = epsilon_min
#         self.epsilon_decay = epsilon_decay
#         self.batch_size = batch_size
#         self.target_update_freq = target_update_freq
#         self.feature_guidance_strength = 0.3
        
#         ae_feature_dim = 256 if ae else 0
        
#         self.online_network = FeatureAwareDuelingDQN(action_dim=action_size, ae_feature_dim=ae_feature_dim).to(device)
#         self.target_network = FeatureAwareDuelingDQN(action_dim=action_size, ae_feature_dim=ae_feature_dim).to(device)
#         self.target_network.load_state_dict(self.online_network.state_dict())
#         self.target_network.eval()
        
#         self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
#         self.loss_function = nn.SmoothL1Loss()
#         self.memory = deque(maxlen=memory_size)
#         self.learning_steps = 0
#         self.high_intensity_indices = []
#         self.feature_priority = 0.7
#         self.intensity_priority = 0.6

#     def get_feature_priority_actions(self, feature_guidance, available_actions):
#         if feature_guidance is None or 'feature_guidance_map' not in feature_guidance:
#             return []
#         guidance_map = feature_guidance['feature_guidance_map']
#         if torch.is_tensor(guidance_map):
#             guidance_map = guidance_map.cpu().numpy()
#         if guidance_map.ndim > 2:
#             guidance_map = np.mean(guidance_map, axis=0)
#         if guidance_map.size == 784:
#             guidance_map = guidance_map.reshape(28, 28)
#         threshold = np.percentile(guidance_map, 70)
#         feature_priority_actions = []
#         for action in available_actions:
#             pixel_pos = action // 2  # ACTION_DIMENSIONS = 2
#             # Ensure pixel_pos is within bounds
#             if pixel_pos >= 784:  # 28*28 = 784
#                 continue
#             row, col = divmod(pixel_pos, 28)
#             if 0 <= row < 28 and 0 <= col < 28:
#                 if guidance_map[row, col] > threshold:
#                     feature_priority_actions.append(action)
#         return feature_priority_actions

#     def act(self, state, available_actions=None, ae_features=None, feature_guidance=None):
#         if available_actions is None or len(available_actions) == 0:
#             return random.randint(0, self.action_size - 1)
#         if random.random() <= self.epsilon:
#             return self._feature_aware_explore(available_actions, feature_guidance)
#         else:
#             return self._feature_aware_exploit(state, available_actions, ae_features, feature_guidance)

#     def _feature_aware_explore(self, available_actions, feature_guidance):
#         # Ensure available_actions is not empty
#         if not available_actions:
#             return random.randint(0, self.action_size - 1)

#         feature_actions = self.get_feature_priority_actions(feature_guidance, available_actions)
#         rand_val = random.random()

#         if feature_actions and rand_val < self.feature_priority:
#             return random.choice(feature_actions)
#         elif self.high_intensity_indices and rand_val < self.intensity_priority:
#             high_intensity_actions = []
#             for pixel_pos in self.high_intensity_indices:
#                 # This is correct for 2 actions
#                 for i in range(2):  # ACTION_DIMENSIONS = 2
#                     action = pixel_pos * 2 + i  # ACTION_DIMENSIONS = 2
#                     if action < self.action_size:  # Bound check
#                         high_intensity_actions.append(action)
#             valid_actions = [a for a in high_intensity_actions if a in available_actions]
#             if valid_actions:
#                 return random.choice(valid_actions)

#         # Fallback to random choice from available_actions
#         return random.choice(available_actions)
        
#     def _feature_aware_exploit(self, state, available_actions, ae_features, feature_guidance):
#         state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
#         # Prepare AE features tensor
#         ae_features_tensor = None
#         if ae_features is not None:
#             ae_features_tensor = torch.FloatTensor(ae_features).to(self.device)
#             if ae_features_tensor.dim() == 1:
#                 ae_features_tensor = ae_features_tensor.unsqueeze(0)
        
#         # Prepare feature guidance map
#         feature_guidance_map = None
#         if feature_guidance is not None and 'feature_guidance_map' in feature_guidance:
#             guidance_map = feature_guidance['feature_guidance_map']
#             if isinstance(guidance_map, np.ndarray):
#                 guidance_map = torch.FloatTensor(guidance_map)
#             if guidance_map.dim() == 1 and guidance_map.numel() == 784:
#                 feature_guidance_map = guidance_map.view(1, 1, 28, 28).to(self.device)
#             elif guidance_map.dim() == 2:
#                 feature_guidance_map = guidance_map.unsqueeze(0).unsqueeze(0).to(self.device)
#             elif guidance_map.dim() == 3:
#                 feature_guidance_map = guidance_map.mean(0).unsqueeze(0).unsqueeze(0).to(self.device)
                
#         with torch.no_grad():
#             q_values = self.online_network(state_tensor, ae_features_tensor, feature_guidance_map)
#             if available_actions is not None and len(available_actions) > 0:
#                 mask = torch.full_like(q_values, -1e9)
#                 mask[0, available_actions] = 0
#                 q_values = q_values + mask
#             return int(q_values.argmax().item())

#     def remember(self, state, action, reward, next_state, done, ae_features=None, next_ae_features=None, feature_guidance=None):
#         # Validate action is within bounds
#         if action >= self.action_size:
#             print(f"[WARN] Invalid action {action} exceeds action size {self.action_size}, skipping")
#             return

#         ae_features_list = ae_features.tolist() if ae_features is not None else None
#         next_ae_features_list = next_ae_features.tolist() if next_ae_features is not None else None
#         feature_guidance_list = feature_guidance if feature_guidance is not None else None
#         self.memory.append((state, action, reward, next_state, done, ae_features_list, next_ae_features_list, feature_guidance_list))
        
#     def replay(self):
#         if len(self.memory) < self.batch_size:
#             return 0.0
            
#         batch = random.sample(self.memory, self.batch_size)
#         states, actions, rewards, next_states, dones, ae_features_list, next_ae_features_list, _ = zip(*batch)
        
#         # Convert to tensors
#         states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
#         actions_tensor = torch.LongTensor(actions).to(self.device)
#         rewards_tensor = torch.FloatTensor(rewards).to(self.device)
#         next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
#         dones_tensor = torch.BoolTensor(dones).to(self.device)
        
#         # Prepare AE features
#         ae_features_tensor = None
#         next_ae_features_tensor = None
        
#         if self.autoencoder is not None and ae_features_list[0] is not None:
#             ae_features_array, next_ae_features_array = [], []
#             for ae_feat, next_ae_feat in zip(ae_features_list, next_ae_features_list):
#                 ae_features_array.append(np.array(ae_feat if ae_feat is not None else np.zeros(256), dtype=np.float32))
#                 next_ae_features_array.append(np.array(next_ae_feat if next_ae_feat is not None else np.zeros(256), dtype=np.float32))
            
#             ae_features_tensor = torch.FloatTensor(np.array(ae_features_array)).to(self.device)
#             next_ae_features_tensor = torch.FloatTensor(np.array(next_ae_features_array)).to(self.device)
            
#             # Ensure correct shape
#             if ae_features_tensor.dim() == 1:
#                 ae_features_tensor = ae_features_tensor.unsqueeze(0)
#             if next_ae_features_tensor.dim() == 1:
#                 next_ae_features_tensor = next_ae_features_tensor.unsqueeze(0)
        
#         # Double DQN update
#         with torch.no_grad():
#             next_online_q = self.online_network(next_states_tensor, next_ae_features_tensor)
#             next_actions = next_online_q.argmax(dim=1)
#             next_target_q = self.target_network(next_states_tensor, next_ae_features_tensor)
#             next_q_values = next_target_q.gather(1, next_actions.unsqueeze(1)).squeeze()
#             target_q_values = rewards_tensor + (~dones_tensor).float() * self.gamma * next_q_values
            
#         current_q_values = self.online_network(states_tensor, ae_features_tensor)
#         current_q_values = current_q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze()
        
#         loss = self.loss_function(current_q_values, target_q_values)
#         self.optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), 1.0)
#         self.optimizer.step()
        
#         self.learning_steps += 1
#         if self.learning_steps % self.target_update_freq == 0:
#             self.target_network.load_state_dict(self.online_network.state_dict())
            
#         return loss.item()

#     def end_episode(self):
#         self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

#     def save(self, filepath):
#         torch.save({
#             'online_state_dict': self.online_network.state_dict(),
#             'target_state_dict': self.target_network.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'epsilon': self.epsilon,
#             'learning_steps': self.learning_steps
#         }, filepath)

#     def load(self, filepath):
#         checkpoint = torch.load(filepath, map_location=self.device)
#         self.online_network.load_state_dict(checkpoint['online_state_dict'])
#         self.target_network.load_state_dict(checkpoint['target_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         self.epsilon = checkpoint['epsilon']
#         self.learning_steps = checkpoint['learning_steps']

#     def set_high_intensity_pixels(self, pixel_indices):
#         self.high_intensity_indices = pixel_indices

#     def get_epsilon(self):
#         return self.epsilon

#     def update_target_network(self):
#         self.target_network.load_state_dict(self.online_network.state_dict())

#     def get_memory_size(self):
#         return len(self.memory)

# # ---------------------------
# # Standard DQN Agent (unchanged, but included for completeness)
# # ---------------------------
# class DQNAgent:
#     """
#     Legacy DQN agent
#     """
#     def __init__(self, action_size, ae=None, learning_rate=1e-4, gamma=0.95, 
#                  epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.998, batch_size=32,
#                  memory_size=20000, target_update_freq=1000, device=torch.device("cpu")):
        
#         self.action_size = action_size
#         self.device = device
#         self.autoencoder = ae
#         self.gamma = gamma
#         self.epsilon = epsilon
#         self.epsilon_min = epsilon_min
#         self.epsilon_decay = epsilon_decay
#         self.batch_size = batch_size
#         self.target_update_freq = target_update_freq
        
#         ae_latent_dim = 256 if ae else 0
        
#         self.online_network = DuelingDQN(action_dim=action_size, ae_latent_dim=ae_latent_dim).to(device)
#         self.target_network = DuelingDQN(action_dim=action_size, ae_latent_dim=ae_latent_dim).to(device)
#         self.target_network.load_state_dict(self.online_network.state_dict())
#         self.target_network.eval()
        
#         self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
#         self.loss_function = nn.SmoothL1Loss()
#         self.memory = deque(maxlen=memory_size)
#         self.learning_steps = 0
#         self.high_intensity_indices = []
#         self.intensity_priority = 0.7

#     # [Other methods remain the same as in your original code]
#     def act(self, state, available_actions=None, ae_features=None):
#         if random.random() <= self.epsilon:
#             return self._explore(available_actions)
#         else:
#             return self._exploit(state, available_actions, ae_features)

#     def _explore(self, available_actions):
#         if available_actions is not None and len(available_actions) > 0:
#             return random.choice(available_actions)
        
#         if self.high_intensity_indices and random.random() < self.intensity_priority:
#             high_intensity_actions = []
#             for pixel_pos in self.high_intensity_indices:
#                 high_intensity_actions.extend([
#                     pixel_pos * 4 + intensity for intensity in range(4)
#                 ])
#             valid_high_actions = [a for a in high_intensity_actions if a in available_actions] if available_actions else high_intensity_actions
#             if valid_high_actions:
#                 return random.choice(valid_high_actions)
        
#         return random.randint(0, self.action_size - 1)

#     def _exploit(self, state, available_actions, ae_features):
#         state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
#         ae_features_tensor = None
#         if ae_features is not None:
#             ae_features_tensor = torch.FloatTensor(ae_features).unsqueeze(0).to(self.device)
        
#         with torch.no_grad():
#             q_values = self.online_network(state_tensor, ae_features_tensor)
            
#             if available_actions is not None and len(available_actions) > 0:
#                 mask = torch.full_like(q_values, -1e9)
#                 mask[0, available_actions] = 0
#                 q_values = q_values + mask
                
#             return int(q_values.argmax().item())

#     def remember(self, state, action, reward, next_state, done, ae_features=None, next_ae_features=None):
#         ae_features_list = ae_features.tolist() if ae_features is not None else None
#         next_ae_features_list = next_ae_features.tolist() if next_ae_features is not None else None
        
#         self.memory.append((state, action, reward, next_state, done, ae_features_list, next_ae_features_list))

#     def replay(self):
#         if len(self.memory) < self.batch_size:
#             return 0.0

#         batch = random.sample(self.memory, self.batch_size)
#         states, actions, rewards, next_states, dones, ae_features_list, next_ae_features_list = zip(*batch)
        
#         states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
#         actions_tensor = torch.LongTensor(actions).to(self.device)
#         rewards_tensor = torch.FloatTensor(rewards).to(self.device)
#         next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
#         dones_tensor = torch.BoolTensor(dones).to(self.device)
        
#         ae_features_tensor = None
#         next_ae_features_tensor = None
        
#         if ae_features_list[0] is not None:
#             ae_features_array = []
#             next_ae_features_array = []
            
#             for ae_feat, next_ae_feat in zip(ae_features_list, next_ae_features_list):
#                 if ae_feat is not None:
#                     ae_features_array.append(np.array(ae_feat, dtype=np.float32))
#                 else:
#                     ae_features_array.append(np.zeros(256, dtype=np.float32))
                
#                 if next_ae_feat is not None:
#                     next_ae_features_array.append(np.array(next_ae_feat, dtype=np.float32))
#                 else:
#                     next_ae_features_array.append(np.zeros(256, dtype=np.float32))
            
#             ae_features_tensor = torch.FloatTensor(np.array(ae_features_array)).to(self.device)
#             next_ae_features_tensor = torch.FloatTensor(np.array(next_ae_features_array)).to(self.device)

#         with torch.no_grad():
#             next_online_q = self.online_network(next_states_tensor, next_ae_features_tensor)
#             next_actions = next_online_q.argmax(dim=1)
            
#             next_target_q = self.target_network(next_states_tensor, next_ae_features_tensor)
#             next_q_values = next_target_q.gather(1, next_actions.unsqueeze(1)).squeeze()
            
#             target_q_values = rewards_tensor + (~dones_tensor).float() * self.gamma * next_q_values

#         current_q_values = self.online_network(states_tensor, ae_features_tensor)
#         current_q_values = current_q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze()

#         loss = self.loss_function(current_q_values, target_q_values)
        
#         self.optimizer.zero_grad()
#         loss.backward()
        
#         torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), 1.0)
#         self.optimizer.step()
        
#         self.learning_steps += 1
#         if self.learning_steps % self.target_update_freq == 0:
#             self.target_network.load_state_dict(self.online_network.state_dict())
        
#         return loss.item()

#     def end_episode(self):
#         self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

#     def save(self, filepath):
#         torch.save({
#             'online_state_dict': self.online_network.state_dict(),
#             'target_state_dict': self.target_network.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'epsilon': self.epsilon,
#             'learning_steps': self.learning_steps
#         }, filepath)

#     def load(self, filepath):
#         checkpoint = torch.load(filepath, map_location=self.device)
#         self.online_network.load_state_dict(checkpoint['online_state_dict'])
#         self.target_network.load_state_dict(checkpoint['target_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         self.epsilon = checkpoint['epsilon']
#         self.learning_steps = checkpoint['learning_steps']

#     def set_high_intensity_pixels(self, pixel_indices):
#         self.high_intensity_indices = pixel_indices

#     def get_epsilon(self):
#         return self.epsilon

#     def update_target_network(self):
#         self.target_network.load_state_dict(self.online_network.state_dict())

#     def get_memory_size(self):
#         return len(self.memory)