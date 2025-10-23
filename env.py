"""
environment.py

Modified InpaintingEnv with adaptive hybrid reward and improved state handling.
"""

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from collections import deque

try:
    from lpips import LPIPS  # pip install lpips
    _HAS_LPIPS = True
except Exception:
    _HAS_LPIPS = False


class InpaintingEnv:
    """
    Environment for RL-based image inpainting (28x28).
    - state: [channels, H, W] where channels = (current_image, mask) normally.
    - Optionally can append feature guidance map as an extra channel if requested.
    """

    def __init__(
        self,
        original_image,
        ae=None,
        discriminator=None,
        mask_size=(10, 10),
        max_steps=800,
        intensity_thr=0.1,
        patience=30,
        device=torch.device("cpu"),
        reward_mode="hybrid_perceptual",  # 'psnr_delta' | 'ssim_delta' | 'lpips_delta' | 'hybrid_perceptual' | 'hybrid_adaptive'
        use_feature_guidance=True,
        hybrid_start_weights=None,
        hybrid_window=20,
        hybrid_update_every=20,
    ):
        # Basic image and model setup
        self.original = self._prepare_image(original_image)  # shape: (28,28), float32 [0..1]
        self.device = device
        self.autoencoder = ae.eval().to(device) if ae is not None else None
        self.discriminator = discriminator.eval().to(device) if discriminator is not None else None

        # Environment parameters
        self.mask_size = mask_size
        self.max_steps = max_steps
        self.intensity_threshold = intensity_thr
        self.patience = patience
        self.reward_mode = reward_mode
        self.use_feature_guidance = use_feature_guidance and (self.autoencoder is not None)

        # Action and tracking
        self.action_dimensions = 2  # number of intensity choices per pixel
        self.high_intensity_pixels = self._find_high_intensity_pixels()
        self.feature_rich_pixels = []

        # State placeholders (initialized in reset)
        self.current_image = None
        self.mask = None
        self.step_count = 0
        self.previous_image = None

        # Metrics for reward deltas
        self.previous_psnr = 0.0
        self.previous_ssim = 0.0
        self.previous_lpips = float('inf')  # lower is better
        self.no_improvement_steps = 0

        # Reward helpers
        self.reward_scale = 1.0
        self.lpips = None
        if _HAS_LPIPS:
            try:
                self.lpips = LPIPS(net='vgg').to(device).eval() if self.autoencoder is not None else None
            except Exception:
                self.lpips = None

        # Adaptive hybrid reward config
        if hybrid_start_weights is None:
            # prefer perceptual initially
            hybrid_start_weights = {'psnr': 0.3, 'ssim': 0.2, 'lpips': 0.5}
        self.hybrid_weights = dict(hybrid_start_weights)
        # if LPIPS not available, zero it out and renormalize
        if (not _HAS_LPIPS) or (self.lpips is None):
            if 'lpips' in self.hybrid_weights:
                self.hybrid_weights['lpips'] = 0.0
            self._renormalize_hybrid_weights()

        # Rolling-window state for adaptive updates
        self.hybrid_window = hybrid_window
        self.hybrid_update_every = hybrid_update_every
        self.recent_episode_metrics = deque(maxlen=self.hybrid_window)
        self.weight_history = []

    def _renormalize_hybrid_weights(self):
        """Normalize hybrid weights to sum to 1 over available metrics."""
        total = 0.0
        for k, v in self.hybrid_weights.items():
            total += float(v) if v is not None else 0.0
        if total <= 0:
            # fallback evenly across available (non-zero) metrics
            keys = [k for k in self.hybrid_weights.keys() if (k != 'lpips') or (_HAS_LPIPS and self.lpips is not None)]
            if not keys:
                # degenerate fallback
                for k in self.hybrid_weights:
                    self.hybrid_weights[k] = 1.0 / len(self.hybrid_weights)
                return
            val = 1.0 / len(keys)
            for k in self.hybrid_weights:
                self.hybrid_weights[k] = val if k in keys else 0.0
            return
        for k in self.hybrid_weights:
            self.hybrid_weights[k] = float(self.hybrid_weights[k]) / float(total)

    def _prepare_image(self, image):
        """Normalize and ensure shape (28,28) float32 [0..1]."""
        img = np.array(image, dtype=np.float32).reshape(28, 28)
        if img.max() > 1.0:
            img = img / 255.0
        return img.astype(np.float32)

    def _find_high_intensity_pixels(self):
        """Return list of pixel indices (flat) with intensity > threshold."""
        coords = []
        for r in range(28):
            for c in range(28):
                if self.original[r, c] > self.intensity_threshold:
                    coords.append(r * 28 + c)
        return coords

    # ---------------------------
    # State utilities (no recursion)
    # ---------------------------
    def reset(self):
        """Reset environment and mask central region."""
        self.current_image = self.original.copy()
        self.mask = np.ones_like(self.current_image, dtype=np.float32)
        self.step_count = 0
        self.no_improvement_steps = 0

        # Mask out central region (zero out pixels and mark mask=0)
        mh, mw = self.mask_size
        sr, sc = (28 - mh) // 2, (28 - mw) // 2
        self.current_image[sr:sr + mh, sc:sc + mw] = 0.0
        self.mask[sr:sr + mh, sc:sc + mw] = 0.0

        # Initialize previous metrics
        self.previous_image = self.current_image.copy()
        self.previous_psnr = psnr(self.original, self.current_image, data_range=1.0)
        self.previous_ssim = ssim(self.original, self.current_image, data_range=1.0)
        self.previous_lpips = self._compute_lpips(self.original, self.current_image)

        # Return numpy state (channels, H, W) as previously used
        return self.get_state_tensor().squeeze().cpu().numpy()

    def get_state_tensor(self, include_guidance=False):
        """
        Return state tensor [1, C, H, W] where C = 2 normally (image, mask).
        If include_guidance=True and autoencoder is available, an extra channel (guidance) is appended.
        """
        state = np.stack([self.current_image, self.mask], axis=0)  # [2, H, W]
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,2,H,W]

        if include_guidance and self.use_feature_guidance:
            guidance_data = self._compute_feature_guidance(state_t)
            if guidance_data is not None:
                state_t = torch.cat([state_t, guidance_data], dim=1)  # [1, 3, H, W]

        return state_t

    def get_state_with_guidance(self):
        """Convenience: returns state tensor with guidance channel appended (if available)."""
        return self.get_state_tensor(include_guidance=True)

    def _compute_feature_guidance(self, state_tensor):
        """Helper to compute guidance without recursion"""
        if self.autoencoder is None:
            return None
            
        with torch.no_grad():
            try:
                # Extract just the image channel (index 0) for AE processing
                image_only = state_tensor[:, 0:1]  # [B,1,H,W]
                guidance = self.autoencoder.get_feature_guidance(image_only)
                fg = guidance['feature_guidance_map']
                
                # Ensure proper shape [1,1,H,W]
                if fg.dim() == 2:
                    fg_t = fg.unsqueeze(0).unsqueeze(0)
                elif fg.dim() == 3:
                    fg_t = fg.unsqueeze(1) if fg.shape[0] == 1 else fg.unsqueeze(0).unsqueeze(0)
                elif fg.dim() == 4:
                    fg_t = fg
                else:
                    fg_t = fg.view(1, 1, 28, 28)
                    
                return fg_t
            except Exception as e:
                print(f"[InpaintingEnv] Guidance computation failed: {e}")
                return None

    # ---------------------------
    # Adaptive hybrid weight update
    # ---------------------------
    def update_hybrid_weights(self, recent_metrics_list, episode_index=None, epsilon=1e-8):
        """
        recent_metrics_list: list of dicts [{'psnr':..,'ssim':..,'lpips':..}, ...] of length up to hybrid_window.
        This computes variance for each metric and sets weights proportional to variance.
        """
        if not recent_metrics_list:
            return self.hybrid_weights

        # collect arrays
        ps = np.array([m.get('psnr', 0.0) for m in recent_metrics_list], dtype=np.float32)
        ss = np.array([m.get('ssim', 0.0) for m in recent_metrics_list], dtype=np.float32)
        lp = np.array([m.get('lpips', 0.0) for m in recent_metrics_list], dtype=np.float32) if _HAS_LPIPS else None

        # Compute variances
        var_ps = float(np.var(ps)) if ps.size > 0 else 0.0
        var_ss = float(np.var(ss)) if ss.size > 0 else 0.0
        var_lp = float(np.var(lp)) if (lp is not None and lp.size > 0) else 0.0

        # If variances are all zero, use epsilon
        raw = {
            'psnr': max(var_ps, epsilon),
            'ssim': max(var_ss, epsilon),
            'lpips': max(var_lp, epsilon) if (lp is not None) else 0.0
        }

        # If LPIPS is unavailable, remove it
        if not (_HAS_LPIPS and self.lpips is not None):
            raw['lpips'] = 0.0

        # Normalize to weights that sum to 1
        s = sum(raw.values())
        if s <= 0:
            self._renormalize_hybrid_weights()
            return self.hybrid_weights

        new_weights = {k: float(raw[k]) / float(s) for k in raw}
        self.hybrid_weights.update(new_weights)
        self._renormalize_hybrid_weights()

        # record history
        if episode_index is None:
            ep = len(self.weight_history)
        else:
            ep = episode_index
        self.weight_history.append({'episode': int(ep), 'weights': dict(self.hybrid_weights)})
        return self.hybrid_weights

    def get_hybrid_weights(self):
        """Return current hybrid weights dict."""
        return dict(self.hybrid_weights)

    def record_episode_metrics(self, metrics_dict):
        """
        Append final episode metrics for adaptive weighting.
        metrics_dict must contain psnr, ssim, lpips (lpips optional if unavailable).
        """
        entry = {'psnr': float(metrics_dict.get('psnr', 0.0)), 'ssim': float(metrics_dict.get('ssim', 0.0))}
        if 'lpips' in metrics_dict and (_HAS_LPIPS and self.lpips is not None):
            entry['lpips'] = float(metrics_dict.get('lpips', 0.0))
        else:
            entry['lpips'] = 0.0 if ('lpips' in self.hybrid_weights and self.hybrid_weights['lpips'] > 0) else 0.0
        self.recent_episode_metrics.append(entry)

    # ---------------------------
    # Rewards
    # ---------------------------
    def _compute_lpips(self, img1, img2):
        """Compute LPIPS distance if available, otherwise return MSE proxy."""
        if self.lpips is None:
            try:
                return float(torch.mean((torch.tensor(img1) - torch.tensor(img2)) ** 2))
            except Exception:
                return float('inf')
        t1 = torch.tensor(img1, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
        t2 = torch.tensor(img2, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
        try:
            return float(self.lpips(t1, t2).item())
        except Exception:
            return float('inf')

    def _reward_psnr_delta(self):
        curr_psnr = psnr(self.original, self.current_image, data_range=1.0)
        delta = curr_psnr - self.previous_psnr
        self.previous_psnr = curr_psnr
        reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
        return reward

    def _reward_ssim_delta(self):
        curr_ssim = ssim(self.original, self.current_image, data_range=1.0)
        delta = curr_ssim - self.previous_ssim
        self.previous_ssim = curr_ssim
        reward = max(0.0, delta * 100.0) + (0.01 if delta > 0 else -0.01)
        return reward

    def _reward_lpips_delta(self):
        curr_lpips = self._compute_lpips(self.original, self.current_image)
        delta = self.previous_lpips - curr_lpips  # lower is better
        self.previous_lpips = curr_lpips
        reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
        return reward

    def _reward_hybrid_perceptual(self):
        psnr_r = self._reward_psnr_delta()
        ssim_r = self._reward_ssim_delta()
        lpips_r = self._reward_lpips_delta()
        reward = 0.4 * psnr_r + 0.4 * ssim_r + 0.2 * lpips_r
        return reward

    def _reward_hybrid_adaptive(self):
        """Compute weighted combination using current hybrid_weights."""
        psnr_r = self._reward_psnr_delta()
        ssim_r = self._reward_ssim_delta()
        lpips_r = self._reward_lpips_delta() if (_HAS_LPIPS and self.lpips is not None) else 0.0

        w = self.hybrid_weights
        p_w = float(w.get('psnr', 0.0))
        s_w = float(w.get('ssim', 0.0))
        l_w = float(w.get('lpips', 0.0)) if (_HAS_LPIPS and self.lpips is not None) else 0.0

        reward = p_w * psnr_r + s_w * ssim_r + l_w * lpips_r
        return reward

    # ---------------------------
    # Actions, step and metrics
    # ---------------------------
    def get_available_actions(self):
        """
        Return list of available (unfilled) actions:
        For each unmasked pixel p (flat idx 0..783), actions are p*4 + intensity_index
        """
        available = []
        flat_mask = self.mask.flatten()
        for pixel_idx in range(28 * 28):
            if flat_mask[pixel_idx] == 0:
                available.extend([pixel_idx * self.action_dimensions + i for i in range(self.action_dimensions)])
        return available

    def step(self, action):
        """
        Apply action and compute reward.
        action: integer in [0, 784*4-1]
        returns: (next_state_numpy, reward, done, info)
        """
        reward = -0.1  # default small penalty
        pixel_pos = action // self.action_dimensions
        row, col = divmod(pixel_pos, 28)
        intensity = (action % self.action_dimensions) / (self.action_dimensions - 1.0)

        if 0 <= row < 28 and 0 <= col < 28 and self.mask[row, col] == 0:
            self.previous_image = self.current_image.copy()
            self.current_image[row, col] = float(intensity)
            self.mask[row, col] = 1.0

            # compute reward according to configured reward mode
            if self.reward_mode == "psnr_delta":
                reward = self._reward_psnr_delta()
            elif self.reward_mode == "ssim_delta":
                reward = self._reward_ssim_delta()
            elif self.reward_mode == "lpips_delta":
                reward = self._reward_lpips_delta()
            elif self.reward_mode == "hybrid_perceptual":
                reward = self._reward_hybrid_perceptual()
            elif self.reward_mode == "hybrid_adaptive":
                reward = self._reward_hybrid_adaptive()
            else:
                raise ValueError(f"Unknown reward mode: {self.reward_mode}")

            # Clipping the reward between [-1, 1] for stabilizing the learning rate
            reward = np.clip(reward, -1.0, 1.0)

            # small threshold to detect no improvement (tunable)
            self.no_improvement_steps += 1 if reward <= 0.01 else 0

        # increment step counter and check termination
        self.step_count += 1
        done = (self.step_count >= self.max_steps) or (np.sum(self.mask == 0) == 0) or (self.no_improvement_steps > self.patience)

        # Return next state (as numpy), reward, done, info
        next_state = self.get_state_tensor().squeeze().cpu().numpy()
        info = {}
        return next_state, reward, done, info

    def compute_reward(self, test_image, absolute=False):
        """
        Compute reward of a given image compared to original.
        
        - absolute=False (default): uses current reward_mode (delta or hybrid) as in RL step.
        - absolute=True: computes absolute PSNR, SSIM, LPIPS, and hybrid score (Original vs test_image).
        """
        prev_image = self.current_image
        self.current_image = test_image
    
        if absolute:
            # Absolute metrics (Original vs test_image)
            abs_psnr = psnr(self.original, self.current_image, data_range=1.0)
            abs_ssim = ssim(self.original, self.current_image, data_range=1.0)
            abs_lpips = self._compute_lpips(self.original, self.current_image) if (_HAS_LPIPS and self.lpips is not None) else 0.0
    
            # Hybrid score using current hybrid weights
            w = self.hybrid_weights
            abs_hybrid = w.get('psnr', 0.0)*abs_psnr + w.get('ssim', 0.0)*abs_ssim + w.get('lpips', 0.0)*abs_lpips
    
            reward = {
                'psnr': float(abs_psnr),
                'ssim': float(abs_ssim),
                'lpips': float(abs_lpips),
                'hybrid': float(abs_hybrid)
            }
        else:
            # Delta-based RL reward (as before)
            if self.reward_mode == "psnr_delta":
                reward = self._reward_psnr_delta()
            elif self.reward_mode == "ssim_delta":
                reward = self._reward_ssim_delta()
            elif self.reward_mode == "lpips_delta":
                reward = self._reward_lpips_delta()
            elif self.reward_mode == "hybrid_perceptual":
                reward = self._reward_hybrid_perceptual()
            elif self.reward_mode == "hybrid_adaptive":
                reward = self._reward_hybrid_adaptive()
            else:
                reward = 0.0
    
        self.current_image = prev_image  # restore original state
        return reward


    def compute_max_metrics(self):
        """
        Compute absolute PSNR, SSIM, LPIPS, and hybrid score for the original image vs itself.
        Returns a dict.
        """
        # Absolute metrics
        max_psnr = psnr(self.original, self.original, data_range=1.0)
        max_ssim = ssim(self.original, self.original, data_range=1.0)
        max_lpips = self._compute_lpips(self.original, self.original) if (_HAS_LPIPS and self.lpips is not None) else 0.0

        # Hybrid score using current weights
        w = self.hybrid_weights
        hybrid = w.get('psnr', 0.0)*max_psnr + w.get('ssim', 0.0)*max_ssim + w.get('lpips', 0.0)*max_lpips

        return {
            'psnr': float(max_psnr),
            'ssim': float(max_ssim),
            'lpips': float(max_lpips),
            'hybrid': float(hybrid)
        }

    
    def get_current_metrics(self):
        """Return dictionary of current image quality metrics and other info."""
        current_psnr = psnr(self.original, self.current_image, data_range=1.0)
        current_ssim = ssim(self.original, self.current_image, data_range=1.0)
        current_lpips = self._compute_lpips(self.original, self.current_image)
        return {
            "psnr": float(current_psnr),
            "ssim": float(current_ssim),
            "lpips": float(current_lpips),
            "step": int(self.step_count),
            "remaining_pixels": int(np.sum(self.mask == 0)),
        }

    def render(self):
        """Return a copy of the current image (numpy 28x28)."""
        return self.current_image.copy()


# ============================================================
# Environment Configuration
# ============================================================
class EnvironmentConfig:
    """Configuration for inpainting environment"""
    def __init__(self):
        self.mask_size = (10, 10)
        self.max_steps = 800
        self.intensity_thr = 0.1
        self.patience = 30
        self.reward_mode = "hybrid_adaptive"
        self.use_feature_guidance = True
        self.hybrid_start_weights = {'psnr': 0.3, 'ssim': 0.2, 'lpips': 0.5}
        self.hybrid_window = 20
        self.hybrid_update_every = 20














# # Modified InpaintingEnv with adaptive hybrid reward
# import numpy as np
# import torch
# import torch.nn.functional as F
# from skimage.metrics import structural_similarity as ssim
# from skimage.metrics import peak_signal_noise_ratio as psnr
# from collections import deque

# try:
#     from lpips import LPIPS  # pip install lpips
#     _HAS_LPIPS = True
# except Exception:
#     _HAS_LPIPS = False


# class InpaintingEnv:
#     """
#     Environment for RL-based image inpainting (28x28).
#     - state: [channels, H, W] where channels = (current_image, mask) normally.
#     - Optionally can append feature guidance map as an extra channel if requested.
#     """

#     def __init__(
#         self,
#         original_image,
#         ae=None,
#         discriminator=None,
#         mask_size=(10, 10),
#         max_steps=800,
#         intensity_thr=0.1,
#         patience=30,
#         device=torch.device("cpu"),
#         reward_mode="hybrid_perceptual",  # 'psnr_delta' | 'ssim_delta' | 'lpips_delta' | 'hybrid_perceptual' | 'hybrid_adaptive'
#         use_feature_guidance=True,
#         hybrid_start_weights=None,
#         hybrid_window=20,
#         hybrid_update_every=20,
#     ):
#         # Basic image and model setup
#         self.original = self._prepare_image(original_image)  # shape: (28,28), float32 [0..1]
#         self.device = device
#         self.autoencoder = ae.eval().to(device) if ae is not None else None
#         self.discriminator = discriminator.eval().to(device) if discriminator is not None else None

#         # Environment parameters
#         self.mask_size = mask_size
#         self.max_steps = max_steps
#         self.intensity_threshold = intensity_thr
#         self.patience = patience
#         self.reward_mode = reward_mode
#         self.use_feature_guidance = use_feature_guidance and (self.autoencoder is not None)

#         # Action and tracking
#         self.action_dimensions = 4  # number of intensity choices per pixel
#         self.high_intensity_pixels = self._find_high_intensity_pixels()
#         self.feature_rich_pixels = []

#         # State placeholders (initialized in reset)
#         self.current_image = None
#         self.mask = None
#         self.step_count = 0
#         self.previous_image = None

#         # Metrics for reward deltas
#         self.previous_psnr = 0.0
#         self.previous_ssim = 0.0
#         self.previous_lpips = float('inf')  # lower is better
#         self.no_improvement_steps = 0

#         # Reward helpers
#         self.reward_scale = 1.0
#         self.lpips = None
#         if _HAS_LPIPS:
#             try:
#                 self.lpips = LPIPS(net='vgg').to(device).eval() if self.autoencoder is not None else None
#             except Exception:
#                 self.lpips = None

#         # Adaptive hybrid reward config
#         # hybrid_start_weights: dict of {'psnr': w, 'ssim': w, 'lpips': w} or None to use default
#         if hybrid_start_weights is None:
#             # prefer perceptual initially
#             hybrid_start_weights = {'psnr': 0.3, 'ssim': 0.2, 'lpips': 0.5}
#         self.hybrid_weights = dict(hybrid_start_weights)
#         # if LPIPS not available, zero it out and renormalize
#         if (not _HAS_LPIPS) or (self.lpips is None):
#             if 'lpips' in self.hybrid_weights:
#                 self.hybrid_weights['lpips'] = 0.0
#             self._renormalize_hybrid_weights()

#         # Rolling-window state for adaptive updates
#         self.hybrid_window = hybrid_window
#         self.hybrid_update_every = hybrid_update_every
#         self.recent_episode_metrics = deque(maxlen=self.hybrid_window)  # each item: {'psnr':..,'ssim':..,'lpips':..}
#         self.weight_history = []  # append tuples (episode_index, weights_dict)

#     def _renormalize_hybrid_weights(self):
#         """Normalize hybrid weights to sum to 1 over available metrics."""
#         total = 0.0
#         for k, v in self.hybrid_weights.items():
#             total += float(v) if v is not None else 0.0
#         if total <= 0:
#             # fallback evenly across available (non-zero) metrics
#             keys = [k for k in self.hybrid_weights.keys() if (k != 'lpips') or (_HAS_LPIPS and self.lpips is not None)]
#             if not keys:
#                 # degenerate fallback
#                 for k in self.hybrid_weights:
#                     self.hybrid_weights[k] = 1.0 / len(self.hybrid_weights)
#                 return
#             val = 1.0 / len(keys)
#             for k in self.hybrid_weights:
#                 self.hybrid_weights[k] = val if k in keys else 0.0
#             return
#         for k in self.hybrid_weights:
#             self.hybrid_weights[k] = float(self.hybrid_weights[k]) / float(total)

#     def _prepare_image(self, image):
#         """Normalize and ensure shape (28,28) float32 [0..1]."""
#         img = np.array(image, dtype=np.float32).reshape(28, 28)
#         if img.max() > 1.0:
#             img = img / 255.0
#         return img.astype(np.float32)

#     def _find_high_intensity_pixels(self):
#         """Return list of pixel indices (flat) with intensity > threshold."""
#         coords = []
#         for r in range(28):
#             for c in range(28):
#                 if self.original[r, c] > self.intensity_threshold:
#                     coords.append(r * 28 + c)
#         return coords

#     # ---------------------------
#     # State utilities (no recursion)
#     # ---------------------------
#     def reset(self):
#         """Reset environment and mask central region."""
#         self.current_image = self.original.copy()
#         self.mask = np.ones_like(self.current_image, dtype=np.float32)
#         self.step_count = 0
#         self.no_improvement_steps = 0

#         # Mask out central region (zero out pixels and mark mask=0)
#         mh, mw = self.mask_size
#         sr, sc = (28 - mh) // 2, (28 - mw) // 2
#         self.current_image[sr:sr + mh, sc:sc + mw] = 0.0
#         self.mask[sr:sr + mh, sc:sc + mw] = 0.0

#         # Initialize previous metrics
#         self.previous_image = self.current_image.copy()
#         self.previous_psnr = psnr(self.original, self.current_image, data_range=1.0)
#         self.previous_ssim = ssim(self.original, self.current_image, data_range=1.0)
#         self.previous_lpips = self._compute_lpips(self.original, self.current_image)

#         # Return numpy state (channels, H, W) as previously used
#         return self.get_state_tensor().squeeze().cpu().numpy()

#     # def get_state_tensor(self, include_guidance=False):
#     #     """
#     #     Return state tensor [1, C, H, W] where C = 2 normally (image, mask).
#     #     If include_guidance=True and autoencoder is available, an extra channel (guidance) is appended.
#     #     IMPORTANT: This function no longer calls get_feature_guidance() to avoid recursion.
#     #     If you need guidance, call get_feature_guidance(state_tensor=...) or get_state_with_guidance().
#     #     """
#     #     state = np.stack([self.current_image, self.mask], axis=0)  # [2, H, W]
#     #     state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,2,H,W]

#     #     if include_guidance and self.use_feature_guidance:
#     #         # compute guidance separately (without calling this function again)
#     #         guidance = self.get_feature_guidance(state_tensor=state_t)
#     #         if guidance is not None and 'feature_guidance_map' in guidance:
#     #             fg = guidance['feature_guidance_map']
#     #             # fg may be torch tensor or numpy; ensure shape [1,1,H,W]
#     #             if isinstance(fg, np.ndarray):
#     #                 fg_t = torch.tensor(fg, dtype=torch.float32, device=self.device)
#     #             else:
#     #                 fg_t = fg.to(self.device).float()
#     #             # Accept shapes: [H,W], [1,H,W], [1,1,H,W]
#     #             if fg_t.dim() == 2:
#     #                 fg_t = fg_t.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
#     #             elif fg_t.dim() == 3:
#     #                 fg_t = fg_t.unsqueeze(1) if fg_t.shape[0] == 1 else fg_t.unsqueeze(1)
#     #             elif fg_t.dim() == 4:
#     #                 pass
#     #             else:
#     #                 fg_t = fg_t.view(1, 1, 28, 28)
#     #             # Concatenate to state channels
#     #             state_t = torch.cat([state_t, fg_t], dim=1)  # [1, 3, H, W]

#     #     return state_t

#     def get_state_with_guidance(self):
#         """Convenience: returns state tensor with guidance channel appended (if available)."""
#         return self.get_state_tensor(include_guidance=True)

#     def get_state_tensor(self, include_guidance=False):
#         """More robust state tensor creation"""
#         state = np.stack([self.current_image, self.mask], axis=0)
#         state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
    
#         if include_guidance and self.use_feature_guidance:
#             # Use the separate method to avoid recursion
#             guidance_data = self._compute_feature_guidance(state_t)
#             if guidance_data is not None:
#                 state_t = torch.cat([state_t, guidance_data], dim=1)
    
#         return state_t

#     def _compute_feature_guidance(self, state_tensor):
#         """Helper to compute guidance without recursion"""
#         if self.autoencoder is None:
#             return None

#         with torch.no_grad():
#             try:
#                 # Extract just the image channel (index 0) for AE processing
#                 image_only = state_tensor[:, 0:1]  # [B,1,H,W]
#                 guidance = self.autoencoder.get_feature_guidance(image_only)
#                 return guidance['feature_guidance_map']
#             except Exception as e:
#                 print(f"Guidance computation failed: {e}")
#                 return None

#     # # ---------------------------
#     # # Feature guidance (no recursion)
#     # ---------------------------
#     def get_feature_guidance(self, state_tensor=None):
#         """
#         Compute and return feature guidance dict from the AE.
#         Does NOT call get_state_tensor() to avoid circular calls.
#         Parameters:
#             state_tensor: optional tensor [1, C, H, W] (C should include image and mask).
#                           If None, this function will build a minimal tensor from current image+mask.
#         Returns:
#             dict containing at least 'feature_guidance_map' (torch.Tensor or np.ndarray) or None.
#         """
#         if not self.use_feature_guidance or self.autoencoder is None:
#             return None

#         # Build a minimal state tensor if not provided (image + mask)
#         if state_tensor is None:
#             state = np.stack([self.current_image, self.mask], axis=0)
#             state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

#         # Ensure on correct device
#         state_tensor = state_tensor.to(self.device).float()

#         # Call AE's guidance method without gradients
#         with torch.no_grad():
#             try:
#                 guidance = self.autoencoder.get_feature_guidance(state_tensor)
#             except Exception as e:
#                 print(f"[InpaintingEnv] Warning: autoencoder.get_feature_guidance failed: {e}")
#                 return None

#         if guidance is None or 'feature_guidance_map' not in guidance:
#             return None

#         fg = guidance['feature_guidance_map']
#         if isinstance(fg, np.ndarray):
#             fg_t = torch.tensor(fg, dtype=torch.float32, device=self.device)
#         else:
#             fg_t = fg.to(self.device).float()

#         if fg_t.dim() == 2:
#             fg_t = fg_t.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
#         elif fg_t.dim() == 3:
#             if fg_t.shape[0] == 1:
#                 fg_t = fg_t.unsqueeze(1)  # [1,1,H,W]
#             else:
#                 fg_t = fg_t.unsqueeze(1)
#         elif fg_t.dim() == 4:
#             pass
#         else:
#             fg_t = fg_t.view(1, 1, 28, 28)

#         guidance_clean = dict(guidance)
#         guidance_clean['feature_guidance_map'] = fg_t
#         return guidance_clean

#     # ---------------------------
#     # Adaptive hybrid weight update
#     # ---------------------------
#     def update_hybrid_weights(self, recent_metrics_list, episode_index=None, epsilon=1e-8):
#         """
#         recent_metrics_list: list of dicts [{'psnr':..,'ssim':..,'lpips':..}, ...] of length up to hybrid_window.
#         This computes variance for each metric and sets weights proportional to variance (higher variance -> higher weight).
#         The intuition: metrics that vary more contain more signal to learn from.
#         """
#         if not recent_metrics_list:
#             return self.hybrid_weights

#         # collect arrays
#         ps = np.array([m.get('psnr', 0.0) for m in recent_metrics_list], dtype=np.float32)
#         ss = np.array([m.get('ssim', 0.0) for m in recent_metrics_list], dtype=np.float32)
#         lp = np.array([m.get('lpips', 0.0) for m in recent_metrics_list], dtype=np.float32) if _HAS_LPIPS else None

#         # Compute variances (or use range if variance is tiny)
#         var_ps = float(np.var(ps)) if ps.size > 0 else 0.0
#         var_ss = float(np.var(ss)) if ss.size > 0 else 0.0
#         var_lp = float(np.var(lp)) if (lp is not None and lp.size > 0) else 0.0

#         # If variances are all zero (degenerate), use std of means or small epsilon
#         raw = {
#             'psnr': max(var_ps, epsilon),
#             'ssim': max(var_ss, epsilon),
#             'lpips': max(var_lp, epsilon) if (lp is not None) else 0.0
#         }

#         # If LPIPS is unavailable, remove it
#         if not (_HAS_LPIPS and self.lpips is not None):
#             raw['lpips'] = 0.0

#         # Normalize to weights that sum to 1
#         s = sum(raw.values())
#         if s <= 0:
#             # fallback: keep previous or uniform
#             self._renormalize_hybrid_weights()
#             return self.hybrid_weights

#         new_weights = {k: float(raw[k]) / float(s) for k in raw}
#         self.hybrid_weights.update(new_weights)
#         self._renormalize_hybrid_weights()

#         # record history
#         if episode_index is None:
#             ep = len(self.weight_history)
#         else:
#             ep = episode_index
#         self.weight_history.append({'episode': int(ep), 'weights': dict(self.hybrid_weights), 'timestamp': None})
#         return self.hybrid_weights

#     def get_hybrid_weights(self):
#         """Return current hybrid weights dict."""
#         return dict(self.hybrid_weights)

#     def record_episode_metrics(self, metrics_dict):
#         """
#         Append final episode metrics for adaptive weighting.
#         metrics_dict must contain psnr, ssim, lpips (lpips optional if unavailable).
#         """
#         # canonicalize
#         entry = {'psnr': float(metrics_dict.get('psnr', 0.0)), 'ssim': float(metrics_dict.get('ssim', 0.0))}
#         if 'lpips' in metrics_dict and (_HAS_LPIPS and self.lpips is not None):
#             entry['lpips'] = float(metrics_dict.get('lpips', 0.0))
#         else:
#             # include a placeholder only if LPIPS is expected to be used (else ignore)
#             entry['lpips'] = 0.0 if ('lpips' in self.hybrid_weights and self.hybrid_weights['lpips'] > 0) else 0.0
#         self.recent_episode_metrics.append(entry)

#     # ---------------------------
#     # Rewards (existing functions reused with minor adapt)
#     # ---------------------------
#     def _compute_lpips(self, img1, img2):
#         """Compute LPIPS distance if available, otherwise return MSE proxy or large value."""
#         if self.lpips is None:
#             try:
#                 return float(torch.mean((torch.tensor(img1) - torch.tensor(img2)) ** 2))
#             except Exception:
#                 return float('inf')
#         t1 = torch.tensor(img1, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
#         t2 = torch.tensor(img2, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
#         try:
#             return float(self.lpips(t1, t2).item())
#         except Exception:
#             return float('inf')

#     def _reward_psnr_delta(self):
#         curr_psnr = psnr(self.original, self.current_image, data_range=1.0)
#         delta = curr_psnr - self.previous_psnr
#         self.previous_psnr = curr_psnr
#         reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
#         return reward

#     def _reward_ssim_delta(self):
#         curr_ssim = ssim(self.original, self.current_image, data_range=1.0)
#         delta = curr_ssim - self.previous_ssim
#         self.previous_ssim = curr_ssim
#         reward = max(0.0, delta * 100.0) + (0.01 if delta > 0 else -0.01)
#         return reward

#     def _reward_lpips_delta(self):
#         curr_lpips = self._compute_lpips(self.original, self.current_image)
#         delta = self.previous_lpips - curr_lpips  # lower is better
#         self.previous_lpips = curr_lpips
#         reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
#         return reward

#     def _reward_hybrid_perceptual(self):
#         psnr_r = self._reward_psnr_delta()
#         ssim_r = self._reward_ssim_delta()
#         lpips_r = self._reward_lpips_delta()
#         reward = 0.4 * psnr_r + 0.4 * ssim_r + 0.2 * lpips_r
#         return reward

#     def _reward_hybrid_adaptive(self):
#         """Compute weighted combination using current hybrid_weights."""
#         # get component rewards but DO NOT modify previous_* too often:
#         # we call the component reward functions that update previous_*.
#         psnr_r = self._reward_psnr_delta()
#         ssim_r = self._reward_ssim_delta()
#         lpips_r = self._reward_lpips_delta() if (_HAS_LPIPS and self.lpips is not None) else 0.0

#         w = self.hybrid_weights
#         # ensure keys exist
#         p_w = float(w.get('psnr', 0.0))
#         s_w = float(w.get('ssim', 0.0))
#         l_w = float(w.get('lpips', 0.0)) if (_HAS_LPIPS and self.lpips is not None) else 0.0

#         # combine; note lpips reward is already defined as positive when perceptual improves
#         reward = p_w * psnr_r + s_w * ssim_r + l_w * lpips_r
#         return reward

#     # ---------------------------
#     # Actions, step and metrics
#     # ---------------------------
#     def get_available_actions(self):
#         """
#         Return list of available (unfilled) actions:
#         For each unmasked pixel p (flat idx 0..783), actions are p*4 + intensity_index
#         """
#         available = []
#         flat_mask = self.mask.flatten()
#         for pixel_idx in range(28 * 28):
#             if flat_mask[pixel_idx] == 0:
#                 available.extend([pixel_idx * self.action_dimensions + i for i in range(self.action_dimensions)])
#         return available

#     def step(self, action):
#         """
#         Apply action and compute reward.
#         action: integer in [0, 784*4-1]
#         returns: (next_state_numpy, reward, done, info)
#         """
#         reward = -0.1  # default small penalty for an invalid/neutral action
#         pixel_pos = action // self.action_dimensions
#         row, col = divmod(pixel_pos, 28)
#         intensity = (action % self.action_dimensions) / (self.action_dimensions - 1.0)

#         if 0 <= row < 28 and 0 <= col < 28 and self.mask[row, col] == 0:
#             self.previous_image = self.current_image.copy()
#             self.current_image[row, col] = float(intensity)
#             self.mask[row, col] = 1.0

#             # compute reward according to configured reward mode
#             if self.reward_mode == "psnr_delta":
#                 reward = self._reward_psnr_delta()
#             elif self.reward_mode == "ssim_delta":
#                 reward = self._reward_ssim_delta()
#             elif self.reward_mode == "lpips_delta":
#                 reward = self._reward_lpips_delta()
#             elif self.reward_mode == "hybrid_perceptual":
#                 reward = self._reward_hybrid_perceptual()
#             elif self.reward_mode == "hybrid_adaptive":
#                 reward = self._reward_hybrid_adaptive()
#             else:
#                 raise ValueError(f"Unknown reward mode: {self.reward_mode}")

#             # Clipping the reward between [-1, 1] for stabilizing the learning rate
#             reward = np.clip(reward, -1.0, 1.0)

#             # small threshold to detect no improvement (tunable)
#             self.no_improvement_steps += 1 if reward <= 0.01 else 0

#         # increment step counter and check termination
#         self.step_count += 1
#         done = (self.step_count >= self.max_steps) or (np.sum(self.mask == 0) == 0) or (self.no_improvement_steps > self.patience)

#         # Return next state (as numpy), reward, done, info
#         next_state = self.get_state_tensor().squeeze().cpu().numpy()
#         info = {}
#         return next_state, reward, done, info

#     def get_current_metrics(self):
#         """Return dictionary of current image quality metrics and other info."""
#         current_psnr = psnr(self.original, self.current_image, data_range=1.0)
#         current_ssim = ssim(self.original, self.current_image, data_range=1.0)
#         current_lpips = self._compute_lpips(self.original, self.current_image)
#         return {
#             "psnr": float(current_psnr),
#             "ssim": float(current_ssim),
#             "lpips": float(current_lpips),
#             "step": int(self.step_count),
#             "remaining_pixels": int(np.sum(self.mask == 0)),
#         }

#     def render(self):
#         """Return a copy of the current image (numpy 28x28)."""
#         return self.current_image.copy()






# # import numpy as np
# # import torch
# # import torch.nn.functional as F
# # from skimage.metrics import structural_similarity as ssim
# # from skimage.metrics import peak_signal_noise_ratio as psnr

# # # Note: lpips is optional but recommended for perceptual rewards.
# # # If lpips is not installed the code still works (LPIPS-based reward will be a no-op).
# # try:
# #     from lpips import LPIPS  # pip install lpips
# #     _HAS_LPIPS = True
# # except Exception:
# #     _HAS_LPIPS = False


# # class InpaintingEnv:
# #     """
# #     Environment for RL-based image inpainting (28x28).
# #     - state: [channels, H, W] where channels = (current_image, mask) normally.
# #     - Optionally can append feature guidance map as an extra channel if requested.
# #     """

# #     def __init__(
# #         self,
# #         original_image,
# #         ae=None,
# #         discriminator=None,
# #         mask_size=(10, 10),
# #         max_steps=800,
# #         intensity_thr=0.1,
# #         patience=30,
# #         device=torch.device("cpu"),
# #         reward_mode="hybrid_perceptual",  # 'psnr_delta' | 'ssim_delta' | 'lpips_delta' | 'hybrid_perceptual'
# #         use_feature_guidance=True,
# #     ):
# #         # Basic image and model setup
# #         self.original = self._prepare_image(original_image)  # shape: (28,28), float32 [0..1]
# #         self.device = device
# #         self.autoencoder = ae.eval().to(device) if ae is not None else None
# #         self.discriminator = discriminator.eval().to(device) if discriminator is not None else None

# #         # Environment parameters
# #         self.mask_size = mask_size
# #         self.max_steps = max_steps
# #         self.intensity_threshold = intensity_thr
# #         self.patience = patience
# #         self.reward_mode = reward_mode
# #         self.use_feature_guidance = use_feature_guidance and (self.autoencoder is not None)

# #         # Action and tracking
# #         self.action_dimensions = 4  # number of intensity choices per pixel
# #         self.high_intensity_pixels = self._find_high_intensity_pixels()
# #         self.feature_rich_pixels = []

# #         # State placeholders (initialized in reset)
# #         self.current_image = None
# #         self.mask = None
# #         self.step_count = 0
# #         self.previous_image = None

# #         # Metrics for reward deltas
# #         self.previous_psnr = 0.0
# #         self.previous_ssim = 0.0
# #         self.previous_lpips = float('inf')  # lower is better
# #         self.no_improvement_steps = 0

# #         # Reward helpers
# #         self.reward_scale = 1.0
# #         self.lpips = None
# #         # if _HAS_LPIPS:
# #         #     try:
# #         #         self.lpips = LPIPS(net='vgg').to(device).eval() if self.autoencoder is not None else None
# #         #     except Exception:
# #         #         self.lpips = None

# #     def _prepare_image(self, image):
# #         """Normalize and ensure shape (28,28) float32 [0..1]."""
# #         img = np.array(image, dtype=np.float32).reshape(28, 28)
# #         if img.max() > 1.0:
# #             img = img / 255.0
# #         return img.astype(np.float32)

# #     def _find_high_intensity_pixels(self):
# #         """Return list of pixel indices (flat) with intensity > threshold."""
# #         coords = []
# #         for r in range(28):
# #             for c in range(28):
# #                 if self.original[r, c] > self.intensity_threshold:
# #                     coords.append(r * 28 + c)
# #         return coords

# #     # ---------------------------
# #     # State utilities (no recursion)
# #     # ---------------------------
# #     def reset(self):
# #         """Reset environment and mask central region."""
# #         self.current_image = self.original.copy()
# #         self.mask = np.ones_like(self.current_image, dtype=np.float32)
# #         self.step_count = 0
# #         self.no_improvement_steps = 0

# #         # Mask out central region (zero out pixels and mark mask=0)
# #         mh, mw = self.mask_size
# #         sr, sc = (28 - mh) // 2, (28 - mw) // 2
# #         self.current_image[sr:sr + mh, sc:sc + mw] = 0.0
# #         self.mask[sr:sr + mh, sc:sc + mw] = 0.0

# #         # Initialize previous metrics
# #         self.previous_image = self.current_image.copy()
# #         self.previous_psnr = psnr(self.original, self.current_image, data_range=1.0)
# #         self.previous_ssim = ssim(self.original, self.current_image, data_range=1.0)
# #         self.previous_lpips = self._compute_lpips(self.original, self.current_image)

# #         # Return numpy state (channels, H, W) as previously used
# #         return self.get_state_tensor().squeeze().cpu().numpy()

# #     def get_state_tensor(self, include_guidance=False):
# #         """
# #         Return state tensor [1, C, H, W] where C = 2 normally (image, mask).
# #         If include_guidance=True and autoencoder is available, an extra channel (guidance) is appended.
# #         IMPORTANT: This function no longer calls get_feature_guidance() to avoid recursion.
# #         If you need guidance, call get_feature_guidance(state_tensor=...) or get_state_with_guidance().
# #         """
# #         state = np.stack([self.current_image, self.mask], axis=0)  # [2, H, W]
# #         state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,2,H,W]

# #         if include_guidance and self.use_feature_guidance:
# #             # compute guidance separately (without calling this function again)
# #             guidance = self.get_feature_guidance(state_tensor=state_t)
# #             if guidance is not None and 'feature_guidance_map' in guidance:
# #                 fg = guidance['feature_guidance_map']
# #                 # fg may be torch tensor or numpy; ensure shape [1,1,H,W]
# #                 if isinstance(fg, np.ndarray):
# #                     fg_t = torch.tensor(fg, dtype=torch.float32, device=self.device)
# #                 else:
# #                     fg_t = fg.to(self.device).float()
# #                 # Accept shapes: [H,W], [1,H,W], [1,1,H,W]
# #                 if fg_t.dim() == 2:
# #                     fg_t = fg_t.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
# #                 elif fg_t.dim() == 3:
# #                     fg_t = fg_t.unsqueeze(0) if fg_t.shape[0] != 1 else fg_t.unsqueeze(1)
# #                 elif fg_t.dim() == 4:
# #                     pass
# #                 else:
# #                     # fallback: reshape to H,W
# #                     fg_t = fg_t.view(1, 1, 28, 28)
# #                 # Concatenate to state channels
# #                 state_t = torch.cat([state_t, fg_t], dim=1)  # [1, 3, H, W]

# #         return state_t

# #     def get_state_with_guidance(self):
# #         """Convenience: returns state tensor with guidance channel appended (if available)."""
# #         return self.get_state_tensor(include_guidance=True)

# #     # ---------------------------
# #     # Feature guidance (no recursion)
# #     # ---------------------------
# #     def get_feature_guidance(self, state_tensor=None):
# #         """
# #         Compute and return feature guidance dict from the AE.
# #         Does NOT call get_state_tensor() to avoid circular calls.
# #         Parameters:
# #             state_tensor: optional tensor [1, C, H, W] (C should include image and mask).
# #                           If None, this function will build a minimal tensor from current image+mask.
# #         Returns:
# #             dict containing at least 'feature_guidance_map' (torch.Tensor or np.ndarray) or None.
# #         """
# #         if not self.use_feature_guidance or self.autoencoder is None:
# #             return None

# #         # Build a minimal state tensor if not provided (image + mask)
# #         if state_tensor is None:
# #             state = np.stack([self.current_image, self.mask], axis=0)
# #             state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

# #         # Ensure on correct device
# #         state_tensor = state_tensor.to(self.device).float()

# #         # Call AE's guidance method without gradients
# #         with torch.no_grad():
# #             try:
# #                 # autoencoder.get_feature_guidance should accept a tensor on device and return dict
# #                 guidance = self.autoencoder.get_feature_guidance(state_tensor)
# #                 # guidance expected keys: 'feature_guidance_map' (tensor [H,W] or [1,1,H,W]), maybe others
# #             except Exception as e:
# #                 # If AE fails, return None (avoid crashing env)
# #                 print(f"[InpaintingEnv] Warning: autoencoder.get_feature_guidance failed: {e}")
# #                 return None

# #         # Normalize/standardize returned guidance map to a consistent torch tensor [1,1,H,W]
# #         if guidance is None or 'feature_guidance_map' not in guidance:
# #             return None

# #         fg = guidance['feature_guidance_map']

# #         # If guidance is tensor or numpy, convert to torch on device
# #         if isinstance(fg, np.ndarray):
# #             fg_t = torch.tensor(fg, dtype=torch.float32, device=self.device)
# #         else:
# #             fg_t = fg.to(self.device).float()

# #         # Accept shapes: [H,W], [1,H,W], [1,1,H,W], [B,1,H,W]
# #         if fg_t.dim() == 2:
# #             fg_t = fg_t.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
# #         elif fg_t.dim() == 3:
# #             # Could be [1,H,W] or [B,H,W]
# #             if fg_t.shape[0] == 1:
# #                 fg_t = fg_t.unsqueeze(1)  # [1,1,H,W]
# #             else:
# #                 fg_t = fg_t.unsqueeze(1)  # treat as [B,1,H,W]
# #         elif fg_t.dim() == 4:
# #             pass
# #         else:
# #             fg_t = fg_t.view(1, 1, 28, 28)

# #         # Put cleaned guidance back into dict (preserve other metrics if present)
# #         guidance_clean = dict(guidance)  # shallow copy
# #         guidance_clean['feature_guidance_map'] = fg_t  # [B,1,H,W] or [1,1,H,W]

# #         return guidance_clean

# #     # ---------------------------
# #     # Rewards
# #     # ---------------------------
# #     def _compute_lpips(self, img1, img2):
# #         """Compute LPIPS distance if available, otherwise return large value or 0 fallback."""
# #         if self.lpips is None:
# #             # If no LPIPS available, return a proxy (MSE) or a large value to avoid false reward
# #             try:
# #                 return float(torch.mean((torch.tensor(img1) - torch.tensor(img2)) ** 2))
# #             except Exception:
# #                 return float('inf')
# #         t1 = torch.tensor(img1, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
# #         t2 = torch.tensor(img2, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(self.device)
# #         try:
# #             return float(self.lpips(t1, t2).item())
# #         except Exception:
# #             return float('inf')

# #     def _reward_psnr_delta(self):
# #         curr_psnr = psnr(self.original, self.current_image, data_range=1.0)
# #         delta = curr_psnr - self.previous_psnr
# #         self.previous_psnr = curr_psnr
# #         reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
# #         # optional logging
# #         # print(f"PSNR Reward: {reward:.6f}, Delta: {delta:.6f}, Current PSNR: {curr_psnr:.6f}")
# #         return reward

# #     def _reward_ssim_delta(self):
# #         curr_ssim = ssim(self.original, self.current_image, data_range=1.0)
# #         delta = curr_ssim - self.previous_ssim
# #         self.previous_ssim = curr_ssim
# #         reward = max(0.0, delta * 100.0) + (0.01 if delta > 0 else -0.01)
# #         return reward

# #     def _reward_lpips_delta(self):
# #         curr_lpips = self._compute_lpips(self.original, self.current_image)
# #         delta = self.previous_lpips - curr_lpips  # lower is better
# #         self.previous_lpips = curr_lpips
# #         reward = max(0.0, delta * 10.0) + (0.01 if delta > 0 else -0.01)
# #         return reward

# #     def _reward_hybrid_perceptual(self):
# #         psnr_r = self._reward_psnr_delta()
# #         ssim_r = self._reward_ssim_delta()
# #         lpips_r = self._reward_lpips_delta()
# #         reward = 0.4 * psnr_r + 0.4 * ssim_r + 0.2 * lpips_r
# #         return reward

# #     # ---------------------------
# #     # Actions, step and metrics
# #     # ---------------------------
# #     def get_available_actions(self):
# #         """
# #         Return list of available (unfilled) actions:
# #         For each unmasked pixel p (flat idx 0..783), actions are p*4 + intensity_index
# #         """
# #         available = []
# #         flat_mask = self.mask.flatten()
# #         for pixel_idx in range(28 * 28):
# #             if flat_mask[pixel_idx] == 0:
# #                 available.extend([pixel_idx * self.action_dimensions + i for i in range(self.action_dimensions)])
# #         return available

# #     def step(self, action):
# #         """
# #         Apply action and compute reward.
# #         action: integer in [0, 784*4-1]
# #         returns: (next_state_numpy, reward, done, info)
# #         """
# #         reward = -0.1  # default small penalty for an invalid/neutral action
# #         pixel_pos = action // self.action_dimensions
# #         row, col = divmod(pixel_pos, 28)
# #         intensity = (action % self.action_dimensions) / (self.action_dimensions - 1.0)

# #         if 0 <= row < 28 and 0 <= col < 28 and self.mask[row, col] == 0:
# #             self.previous_image = self.current_image.copy()
# #             self.current_image[row, col] = float(intensity)
# #             self.mask[row, col] = 1.0

# #             # compute reward according to configured reward mode
# #             if self.reward_mode == "psnr_delta":
# #                 reward = self._reward_psnr_delta()
# #             elif self.reward_mode == "ssim_delta":
# #                 reward = self._reward_ssim_delta()
# #             elif self.reward_mode == "lpips_delta":
# #                 reward = self._reward_lpips_delta()
# #             elif self.reward_mode == "hybrid_perceptual":
# #                 reward = self._reward_hybrid_perceptual()
# #             else:
# #                 raise ValueError(f"Unknown reward mode: {self.reward_mode}")

# #             # Clipping the reeward between [-1, 1] for stablizing the learning rate
# #             reward = np.clip(reward, -1.0, 1.0)
            
# #             # small threshold to detect no improvement (tunable)
# #             self.no_improvement_steps += 1 if reward <= 0.01 else 0

# #         # increment step counter and check termination
# #         self.step_count += 1
# #         done = (self.step_count >= self.max_steps) or (np.sum(self.mask == 0) == 0) or (self.no_improvement_steps > self.patience)

# #         # Return next state (as numpy), reward, done, info
# #         next_state = self.get_state_tensor().squeeze().cpu().numpy()
# #         info = {}
# #         return next_state, reward, done, info

# #     def get_current_metrics(self):
# #         """Return dictionary of current image quality metrics and other info."""
# #         current_psnr = psnr(self.original, self.current_image, data_range=1.0)
# #         current_ssim = ssim(self.original, self.current_image, data_range=1.0)
# #         current_lpips = self._compute_lpips(self.original, self.current_image)
# #         return {
# #             "psnr": float(current_psnr),
# #             "ssim": float(current_ssim),
# #             "lpips": float(current_lpips),
# #             "step": int(self.step_count),
# #             "remaining_pixels": int(np.sum(self.mask == 0)),
# #         }

# #     def render(self):
# #         """Return a copy of the current image (numpy 28x28)."""
# #         return self.current_image.copy()
