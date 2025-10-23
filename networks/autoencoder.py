# networks/autoencoder.py
# Improved AutoEncoder for inpainting + reinforcement learning guidance
# Compatible with DQNAgent and Environment interfaces.

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# Utility: Weight Initialization
# ---------------------------
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# ---------------------------
# Encoder
# ---------------------------
class Encoder(nn.Module):
    """
    Encoder that extracts hierarchical features.
    Maintains same spatial downsampling steps (3 levels) for 28x28 inputs.
    """

    def __init__(self, input_channels=1, base_channels=32):
        super().__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.enc1 = conv_block(input_channels, base_channels)   # 28x28
        self.pool1 = nn.MaxPool2d(2)                            # 14x14
        self.enc2 = conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)                            # 7x7
        self.enc3 = conv_block(base_channels * 2, base_channels * 4)

        self.apply(init_weights)

    def forward(self, x):
        e1 = self.enc1(x)   # 28x28
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)  # 14x14
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)  # 7x7
        return e1, e2, e3

# ---------------------------
# Attention Module
# ---------------------------
class AttentionModule(nn.Module):
    """Spatial attention over the bottleneck features."""
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.apply(init_weights)

    def forward(self, x):
        att = self.sigmoid(self.conv(x))
        return att

# ---------------------------
# Decoder (U-Net style with skip connections)
# ---------------------------
class Decoder(nn.Module):
    def __init__(self, output_channels=1, base_channels=32):
        super().__init__()

        # Upsample 7x7 → 14x14
        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )

        # Upsample 14x14 → 28x28
        self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        self.out_conv = nn.Conv2d(base_channels, output_channels, kernel_size=1)

        self.apply(init_weights)

    def forward(self, bottleneck, skip_e2, skip_e1):
        x = self.up1(bottleneck)              # 7x7 → 14x14
        x = torch.cat([x, skip_e2], dim=1)    # concat skip connection
        x = self.dec1(x)

        x = self.up2(x)                       # 14x14 → 28x28
        x = torch.cat([x, skip_e1], dim=1)
        x = self.dec2(x)

        out = torch.sigmoid(self.out_conv(x))
        return out

# ---------------------------
# Discriminator (for 28x28 grayscale)
# ---------------------------
class Discriminator(nn.Module):
    """
    Lightweight patch discriminator for 28x28 inputs.
    """
    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),   # 28 -> 14
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),  # 14 -> 7
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=1, padding=1),  # keep 7x7
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 4, 1, 3, stride=1, padding=1),  # 7x7 -> 7x7
        )

        self.sig = nn.Sigmoid()
        self.apply(init_weights)

    def forward(self, x):
        out = self.features(x)
        return self.sig(out)

# ---------------------------
# AutoEncoder (for inpainting + RL guidance)
# ---------------------------
class AutoEncoder(nn.Module):
    """
    Improved AutoEncoder with perceptual and adversarial loss support.
    Interfaces with RL environment for feature guidance.
    """

    def __init__(self, input_channels=1, base_channels=32, feature_dim=128):
        super().__init__()

        self.encoder = Encoder(input_channels, base_channels)
        self.decoder = Decoder(output_channels=1, base_channels=base_channels)
        self.attention = AttentionModule(in_channels=base_channels * 4)

        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 4, feature_dim),
            nn.ReLU(inplace=True),
        )

        self.perceptual_head = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.feature_dim = feature_dim
        self.base_channels = base_channels
        self.apply(init_weights)

        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    def forward(self, x):
        e1, e2, e3 = self.encoder(x)
        att = self.attention(e3)
        e3_mod = e3 * (1.0 + att)
        recon = self.decoder(e3_mod, e2, e1)
        final_features = self.projector(e3_mod)

        features = {
            "low_level": e1,
            "mid_level": e2,
            "high_level": e3,
            "attention_map": att,
            "final_features": final_features,
        }
        return recon, features, None

    @torch.no_grad()
    def get_feature_guidance(self, x):
        recon, features, _ = self.forward(x)
        att = features["attention_map"]
        # Upsample attention to match 28x28
        att_up = F.interpolate(att, size=(28, 28), mode='bilinear', align_corners=False)
        return {
            "feature_guidance_map": att_up,
            "final_features": features["final_features"]
        }

    def get_perceptual_loss(self, pred, target):
        try:
            _, _, feat_pred = self.encoder(pred)
            _, _, feat_tgt = self.encoder(target)
            p_pred = self.perceptual_head(feat_pred)
            p_tgt = self.perceptual_head(feat_tgt)
            return self.mse(p_pred, p_tgt)
        except Exception:
            return self.mse(pred, target)

    def get_joint_loss(self, pred, target, discriminator=None, real_labels=None,
                       adv_weight=1e-3, perc_weight=0.1, recon_weight=1.0):
        recon_loss = self.l1(pred, target)
        perc_loss = self.get_perceptual_loss(pred, target)

        adv_loss = torch.tensor(0.0, device=pred.device)
        if discriminator is not None:
            fake_out = discriminator(pred)
            gen_labels = torch.ones_like(fake_out, device=pred.device) * 0.9
            try:
                adv_loss = self.bce(fake_out, gen_labels)
            except Exception:
                adv_loss = self.mse(fake_out, gen_labels)

        total = recon_weight * recon_loss + perc_weight * perc_loss + adv_weight * adv_loss

        comps = {
            'reconstruction': float(recon_loss.detach().cpu().item()),
            'perceptual': float(perc_loss.detach().cpu().item()),
            'adversarial': float(adv_loss.detach().cpu().item()),
            'total': float(total.detach().cpu().item())
        }

        return total, comps


# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import torchvision

# # class FeatureAwareAutoEncoder(nn.Module):
# #     """

# #     Improvements :
# #         - Discriminator pressure -> Strong early, may overpower
# #         - Perceptual consistency -> Underweighted

# #     Save intermediate reconstructions
# #     Visualize whether masked areas are improving structurally

# #     Enhanced AutoEncoder with explicit feature extraction for RL guidance.
# #     """
# #     def __init__(self, in_channels=2, out_channels=1, base_channels=32):
# #         super(FeatureAwareAutoEncoder, self).__init__()
        
# #         # Enhanced Encoder with feature preservation
# #         self.enc1 = nn.Sequential(
# #             nn.Conv2d(in_channels, base_channels, 3, padding=1),
# #             nn.BatchNorm2d(base_channels),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(base_channels, base_channels, 3, padding=1),
# #             nn.BatchNorm2d(base_channels),
# #             nn.ReLU(inplace=True)
# #         )
# #         self.pool1 = nn.MaxPool2d(2)  # 28x28 -> 14x14
        
# #         self.enc2 = nn.Sequential(
# #             nn.Conv2d(base_channels, base_channels*2, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*2),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*2),
# #             nn.ReLU(inplace=True)
# #         )
# #         self.pool2 = nn.MaxPool2d(2)  # 14x14 -> 7x7
        
# #         # Bottleneck
# #         self.bottleneck = nn.Sequential(
# #             nn.Conv2d(base_channels*2, base_channels*4, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*4),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(base_channels*4, base_channels*4, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*4),
# #             nn.ReLU(inplace=True)
# #         )
        
# #         # Feature attention module
# #         self.feature_attention = nn.Sequential(
# #             nn.AdaptiveAvgPool2d(1),
# #             nn.Conv2d(base_channels*4, base_channels//4, 1),
# #             nn.ReLU(),
# #             nn.Conv2d(base_channels//4, base_channels*4, 1),
# #             nn.Sigmoid()
# #         )
        
# #         # Enhanced Decoder
# #         self.up1 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2, stride=2)
# #         self.dec1 = nn.Sequential(
# #             nn.Conv2d(base_channels*4, base_channels*2, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*2),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1),
# #             nn.BatchNorm2d(base_channels*2),
# #             nn.ReLU(inplace=True)
# #         )
        
# #         self.up2 = nn.ConvTranspose2d(base_channels*2, base_channels, 2, stride=2)
# #         self.dec2 = nn.Sequential(
# #             nn.Conv2d(base_channels*2, base_channels, 3, padding=1),
# #             nn.BatchNorm2d(base_channels),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(base_channels, base_channels, 3, padding=1),
# #             nn.BatchNorm2d(base_channels),
# #             nn.ReLU(inplace=True)
# #         )
        
# #         # Output layer
# #         self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
# #         self.sigmoid = nn.Sigmoid()
        
# #         # Feature extraction heads
# #         self.edge_detector = nn.Sequential(
# #             nn.Conv2d(base_channels, base_channels//2, 3, padding=1),
# #             nn.ReLU(),
# #             nn.Conv2d(base_channels//2, 1, 3, padding=1),
# #             nn.Sigmoid()
# #         )
        
# #         self.curve_detector = nn.Sequential(
# #             nn.Conv2d(base_channels, base_channels//2, 3, padding=1),
# #             nn.ReLU(),
# #             nn.Conv2d(base_channels//2, 1, 3, padding=1),
# #             nn.Sigmoid()
# #         )

# #     def extract_structural_features(self, x):
# #         """Extract structural features like edges and curves"""
# #         # Use encoder features for structural analysis
# #         e1 = self.enc1(x)
        
# #         edges = self.edge_detector(e1)
# #         curves = self.curve_detector(e1)
        
# #         return edges, curves

# #     def forward(self, x):
# #         # Encoder
# #         e1 = self.enc1(x)      # [B, 32, 28, 28]
# #         p1 = self.pool1(e1)    # [B, 32, 14, 14]
        
# #         e2 = self.enc2(p1)     # [B, 64, 14, 14]
# #         p2 = self.pool2(e2)    # [B, 64, 7, 7]
        
# #         # Bottleneck with attention
# #         b = self.bottleneck(p2)  # [B, 128, 7, 7]
# #         attention_weights = self.feature_attention(b)
# #         b = b * attention_weights
        
# #         # Decoder with skip connections
# #         u1 = self.up1(b)       # [B, 64, 14, 14]
# #         u1 = torch.cat([u1, e2], dim=1)  # [B, 128, 14, 14]
# #         d1 = self.dec1(u1)     # [B, 64, 14, 14]
        
# #         u2 = self.up2(d1)      # [B, 32, 28, 28]
# #         u2 = torch.cat([u2, e1], dim=1)  # [B, 64, 28, 28]
# #         d2 = self.dec2(u2)     # [B, 32, 28, 28]
        
# #         # Output
# #         reconstruction = self.sigmoid(self.out_conv(d2))
        
# #         # Extract structural features
# #         structural_features = self.extract_structural_features(x)
        
# #         # Multi-scale features for RL agent
# #         features = {
# #             'low_level': e1,        # High resolution features
# #             'mid_level': e2,        # Intermediate features  
# #             'high_level': b,        # Semantic features
# #             'edges': structural_features[0],
# #             'curves': structural_features[1],
# #             'attention_map': attention_weights
# #         }
        
# #         return reconstruction, features

# # class SemanticFeatureExtractor(nn.Module):
# #     """
# #     Lightweight semantic feature extractor for MNIST
# #     """
# #     def __init__(self):
# #         super(SemanticFeatureExtractor, self).__init__()
        
# #         self.feature_net = nn.Sequential(
# #             # Block 1
# #             nn.Conv2d(1, 32, 3, padding=1),
# #             nn.BatchNorm2d(32),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(32, 32, 3, padding=1),
# #             nn.BatchNorm2d(32),
# #             nn.ReLU(inplace=True),
# #             nn.MaxPool2d(2),  # 14x14
            
# #             # Block 2
# #             nn.Conv2d(32, 64, 3, padding=1),
# #             nn.BatchNorm2d(64),
# #             nn.ReLU(inplace=True),
# #             nn.Conv2d(64, 64, 3, padding=1),
# #             nn.BatchNorm2d(64),
# #             nn.ReLU(inplace=True),
# #             nn.MaxPool2d(2),  # 7x7
            
# #             # Block 3
# #             nn.Conv2d(64, 128, 3, padding=1),
# #             nn.BatchNorm2d(128),
# #             nn.ReLU(inplace=True),
# #             nn.AdaptiveAvgPool2d((4, 4))
# #         )
        
# #         # Feature projection - FIXED: Use consistent architecture
# #         self.shape_detector = nn.Sequential(
# #             nn.Conv2d(128, 64, 1),
# #             nn.ReLU(),
# #             nn.AdaptiveAvgPool2d(1),
# #             nn.Flatten(),
# #             nn.Linear(64, 10)  # 10 shape types for MNIST
# #         )
        
# #         self.pattern_detector = nn.Sequential(
# #             nn.Conv2d(128, 64, 1),
# #             nn.ReLU(),
# #             nn.AdaptiveAvgPool2d(1),
# #             nn.Flatten(),
# #             nn.Linear(64, 8)  # 8 pattern types
# #         )

# #     def forward(self, x):
# #         features = self.feature_net(x)  # [B, 128, 4, 4]
        
# #         shape_features = self.shape_detector(features)  # [B, 10]
# #         pattern_features = self.pattern_detector(features)  # [B, 8]
        
# #         return {
# #             'semantic_features': features,  # [B, 128, 4, 4]
# #             'shape_features': shape_features,  # [B, 10]
# #             'pattern_features': pattern_features,  # [B, 8]
# #             'shape_confidence': F.softmax(shape_features, dim=1),  # [B, 10]
# #             'pattern_confidence': F.softmax(pattern_features, dim=1)  # [B, 8]
# #         }

# # class AutoEncoder(nn.Module):
# #     """
# #     Main AutoEncoder with comprehensive feature extraction
# #     """
# #     def __init__(self, in_channels=2, out_channels=1):
# #         super(AutoEncoder, self).__init__()
        
# #         self.structural_ae = FeatureAwareAutoEncoder(in_channels, out_channels)
# #         self.semantic_extractor = SemanticFeatureExtractor()
        
# #         # Feature fusion
# #         self.feature_fusion = nn.Sequential(
# #             nn.Conv2d(128 + 128 + 1 + 1, 256, 1),  # high_level + semantic + edges + curves
# #             nn.BatchNorm2d(256),
# #             nn.ReLU(inplace=True),
# #             nn.AdaptiveAvgPool2d(1)
# #         )
        
# #         # Feature projection for DQN
# #         self.feature_projection = nn.Sequential(
# #             nn.Linear(256 + 10 + 8, 512),  # fused_features + shape + pattern
# #             nn.ReLU(),
# #             nn.Linear(512, 256)  # Final feature vector for DQN
# #         )

# #     def forward(self, x):
# #         # Structural reconstruction and features
# #         reconstruction, structural_features = self.structural_ae(x)
        
# #         # Extract image part for semantic features
# #         image_input = x[:, :1, :, :]  # [B, 1, 28, 28]
        
# #         # Semantic features
# #         semantic_features = self.semantic_extractor(image_input)
        
# #         # Prepare features for fusion
# #         high_level = F.adaptive_avg_pool2d(structural_features['high_level'], (4, 4))
# #         semantic_pooled = semantic_features['semantic_features']
# #         edges_pooled = F.adaptive_avg_pool2d(structural_features['edges'], (4, 4))
# #         curves_pooled = F.adaptive_avg_pool2d(structural_features['curves'], (4, 4))
        
# #         # Feature fusion
# #         fused = torch.cat([high_level, semantic_pooled, edges_pooled, curves_pooled], dim=1)
# #         fused_features = self.feature_fusion(fused)
        
# #         # Handle different batch sizes and dimensions
# #         if fused_features.dim() == 4:
# #             fused_features = fused_features.squeeze(-1).squeeze(-1)  # [B, 256]
        
# #         # Combine with shape and pattern information
# #         shape_info = semantic_features['shape_features']  # [B, 10]
# #         pattern_info = semantic_features['pattern_features']  # [B, 8]
        
# #         # Ensure all tensors have the same batch dimension
# #         batch_size = fused_features.size(0)
# #         if fused_features.dim() == 1 and batch_size == 1:
# #             fused_features = fused_features.unsqueeze(0)
        
# #         combined_features = torch.cat([fused_features, shape_info, pattern_info], dim=1)
# #         final_features = self.feature_projection(combined_features)
        
# #         return reconstruction, final_features, structural_features

# #     def get_feature_guidance(self, state_tensor):
# #         """
# #         Extract feature guidance for RL agent
# #         """
# #         with torch.no_grad():
# #             reconstruction, features, structural_features = self.forward(state_tensor)
            
# #             # Create feature guidance map
# #             edge_map = structural_features['edges']  # [B,1,H,W]
# #             curve_map = structural_features['curves']  # [B,1,H,W]
# #             attention_map = structural_features['attention_map'].mean(dim=1, keepdim=True)  # [B,1,1,1]
            
# #             # Upsample attention map to match image size
# #             attention_upsampled = F.interpolate(attention_map, size=(28, 28), mode='bilinear', align_corners=False)
            
# #             # Combine feature maps - all now [B,1,28,28]
# #             feature_guidance = (edge_map + curve_map + attention_upsampled) / 3.0
            
# #             return {
# #                 'feature_guidance_map': feature_guidance.squeeze(),  # Remove batch/channel dims for [28,28]
# #                 'edge_strength': edge_map.mean(),
# #                 'curve_strength': curve_map.mean(),
# #                 'attention_focus': attention_map.mean(),
# #                 'reconstruction_confidence': torch.exp(-F.mse_loss(reconstruction, state_tensor[:, :1, :, :]))
# #             }

# #     def get_perceptual_loss(self, pred, target):
# #         """
# #         Compute perceptual loss using semantic features.
# #         """
# #         pred_features = self.semantic_extractor(pred)
# #         target_features = self.semantic_extractor(target)
        
# #         perceptual_loss = 0.0
# #         for key in ['semantic_features']:
# #             if key in pred_features and key in target_features:
# #                 pred_feat = pred_features[key]
# #                 target_feat = target_features[key]
# #                 perceptual_loss += F.mse_loss(pred_feat, target_feat)
        
# #         return perceptual_loss

# #     def get_joint_loss(self, pred, target, discriminator=None, real_labels=None):
# #         """
# #         Compute Context Encoders joint loss (L2 + Adversarial + Perceptual).
# #         """
# #         # Reconstruction loss (L2)
# #         reconstruction_loss = F.mse_loss(pred, target)
        
# #         # Adversarial loss
# #         adversarial_loss = 0.0
# #         if discriminator is not None and real_labels is not None:
# #             fake_scores = discriminator(pred)
# #             adversarial_loss = F.binary_cross_entropy(fake_scores, real_labels)
        
# #         # Perceptual loss
# #         perceptual_loss = self.get_perceptual_loss(pred, target)
        
# #         # Combine losses (Context Encoders weighting)
# #         joint_loss = reconstruction_loss + 0.001 * adversarial_loss + 0.01 * perceptual_loss
        
# #         return joint_loss, {
# #             'reconstruction': reconstruction_loss.item(),
# #             'adversarial': adversarial_loss.item() if adversarial_loss != 0 else 0.0,
# #             'perceptual': perceptual_loss.item(),
# #             'total': joint_loss.item()
# #         }

# # class Discriminator(nn.Module):
# #     """
# #     Discriminator network for adversarial training, adapted for 28x28 images.
# #     """
# #     def __init__(self, in_channels=1):
# #         super(Discriminator, self).__init__()
        
# #         self.network = nn.Sequential(
# #             # Input: 1x28x28
# #             nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),  # 14x14
# #             nn.LeakyReLU(0.2, inplace=True),
            
# #             nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 7x7
# #             nn.BatchNorm2d(128),
# #             nn.LeakyReLU(0.2, inplace=True),
            
# #             nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 3x3
# #             nn.BatchNorm2d(256),
# #             nn.LeakyReLU(0.2, inplace=True),
            
# #             nn.Conv2d(256, 512, 3, stride=1, padding=0),  # 1x1
# #             nn.BatchNorm2d(512),
# #             nn.LeakyReLU(0.2, inplace=True),
            
# #             nn.Conv2d(512, 1, 1, stride=1, padding=0),  # 1x1
# #             nn.Sigmoid()
# #         )
    
# #     def forward(self, x):
# #         return self.network(x)







































