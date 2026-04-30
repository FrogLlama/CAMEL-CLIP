# Channel-Aware CBraMod Transformer

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

from .criss_cross_transformer import TransformerEncoderLayer, TransformerEncoder
from .channel_encoding import ChannelNameEmbedding


class CBraModChannelAware(nn.Module):
    """
    Channel-Aware CBraMod Transformer.

    Key differences from original CBraMod:
    - No positional encoding (channel order independent)
    - Channel identity via ChannelNameEmbedding
    - Temporal position encoding for patches only
    """

    def __init__(
        self,
        in_dim: int = 200,
        out_dim: int = 200,
        d_model: int = 200,
        dim_feedforward: int = 800,
        num_patches: int = 6,
        n_layer: int = 12,
        nhead: int = 8,
    ):
        """
        Args:
            in_dim: Input patch size (default 200 for 2-second patches at 100Hz)
            out_dim: Output dimension per patch
            d_model: Model dimension (must be even for criss-cross attention)
            dim_feedforward: Feedforward dimension
            num_patches: Number of patches per channel (default 6 for TUAB)
            n_layer: Number of transformer layers
            nhead: Number of attention heads
        """
        super().__init__()

        assert d_model % 2 == 0, f"d_model must be even for criss-cross attention, got {d_model}"

        self.d_model = d_model
        self.num_patches = num_patches

        # Patch embedding with channel identity (no positional encoding)
        self.patch_embedding = PatchEmbeddingChannelAware(
            in_dim=in_dim,
            d_model=d_model,
            num_patches=num_patches,
        )

        # Criss-cross transformer encoder (unchanged)
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            norm_first=True,
            activation=F.gelu
        )
        self.encoder = TransformerEncoder(
            encoder_layer,
            num_layers=n_layer,
            enable_nested_tensor=False
        )

        # Output projection
        self.proj_out = nn.Linear(d_model, out_dim)

        # Initialize weights
        self.apply(_weights_init)

    def forward(
        self,
        x: torch.Tensor,
        channel_names: List[str],
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, P, patch_size)
            channel_names: List of C channel names (e.g., ["EEG FP1-REF", "EEG FP2-REF", ...])
            mask: Optional mask tensor (for masked pre-training)

        Returns:
            Output tensor of shape (B, C, P, out_dim)
        """
        # Patch embedding with channel identity
        patch_emb = self.patch_embedding(x, channel_names, mask)  # (B, C, P, d_model)

        # Criss-cross transformer encoding
        feats = self.encoder(patch_emb)  # (B, C, P, d_model)

        # Output projection
        out = self.proj_out(feats)  # (B, C, P, out_dim)

        return out


class PatchEmbeddingChannelAware(nn.Module):
    """
    Patch embedding with channel name identity and temporal position encoding.

    Changes from original PatchEmbedding:
    - REMOVED: Conv2D positional encoding (order-dependent)
    - ADDED: Learnable temporal position encoding (patch order)
    - ADDED: Channel name embedding (channel identity)
    """

    def __init__(
        self,
        in_dim: int = 200,
        d_model: int = 200,
        num_patches: int = 6,
    ):
        """
        Args:
            in_dim: Input patch size
            d_model: Model dimension
            num_patches: Number of patches per channel
        """
        super().__init__()

        self.d_model = d_model
        self.num_patches = num_patches

        # Mask encoding for masked pre-training (unchanged)
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)

        # Patch projection (unchanged from original)
        # Input: (B, 1, C*P, patch_size) → Output: (B, 25, C*P, 8)
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25),
            nn.GELU(),

            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),

            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )

        # Spectral projection (unchanged from original)
        # FFT gives 101 frequency bins for patch_size=200
        self.spectral_proj = nn.Sequential(
            nn.Linear(101, d_model),
            nn.Dropout(0.1),
        )

        # Shape: (1, 1, num_patches, d_model) - broadcasts over B and C
        self.temporal_pos = nn.Parameter(
            torch.randn(1, 1, num_patches, d_model) * 0.02
        )

        self.channel_embedding = ChannelNameEmbedding(output_dim=d_model)

    def forward(
        self,
        x: torch.Tensor,
        channel_names: List[str],
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, P, patch_size)
            channel_names: List of C channel names
            mask: Optional mask tensor

        Returns:
            Patch embeddings of shape (B, C, P, d_model)
        """
        bz, ch_num, patch_num, patch_size = x.shape

        # Apply mask if provided (for masked pre-training)
        if mask is None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding

        # 1. Patch projection (original logic)
        # Reshape: (B, C, P, S) → (B, 1, C*P, S)
        mask_x_flat = mask_x.contiguous().view(bz, 1, ch_num * patch_num, patch_size)
        patch_emb = self.proj_in(mask_x_flat)  # (B, 25, C*P, 8)
        # Reshape back: (B, 25, C*P, 8) → (B, C*P, 25, 8) → (B, C, P, d_model)
        patch_emb = patch_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, self.d_model)

        # 2. Spectral features (original logic)
        mask_x_spec = mask_x_flat.contiguous().view(bz * ch_num * patch_num, patch_size)
        spectral = torch.fft.rfft(mask_x_spec, dim=-1, norm='forward')
        spectral = torch.abs(spectral).contiguous().view(bz, ch_num, patch_num, 101)
        spectral_emb = self.spectral_proj(spectral)  # (B, C, P, d_model)
        patch_emb = patch_emb + spectral_emb

        # self.temporal_pos: (1, 1, P_max, d_model) → slice or interpolate to match actual P
        if patch_num == self.temporal_pos.shape[2]:
            # Same patch count - use directly
            temporal_pos = self.temporal_pos
        elif patch_num < self.temporal_pos.shape[2]:
            # Fewer patches - slice the first patch_num positions
            temporal_pos = self.temporal_pos[:, :, :patch_num, :]
        else:
            # More patches - interpolate position embeddings
            temporal_pos = F.interpolate(
                self.temporal_pos.permute(0, 3, 1, 2),  # (1, d_model, 1, P_max)
                size=(1, patch_num),
                mode='bilinear',
                align_corners=False
            ).permute(0, 2, 3, 1)  # (1, 1, P, d_model)
        patch_emb = patch_emb + temporal_pos

        ch_emb = self.channel_embedding(channel_names)  # (C, d_model)
        ch_emb = ch_emb.unsqueeze(0).unsqueeze(2)  # (1, C, 1, d_model)
        patch_emb = patch_emb + ch_emb  # broadcasts to (B, C, P, d_model)

        return patch_emb


def _weights_init(m):
    """Initialize weights (same as original CBraMod)."""
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class CBraModEncoderChannelAware(nn.Module):
    """
    Wrapper for CBraModChannelAware that matches the interface of CBraModEncoder.
    Used in CLIP model.
    """

    def __init__(
        self,
        emb_dim: int = 200,
        n_chans: int = 21,
        num_patches: int = 6,
        patch_size: int = 200,
        trainable: bool = True,
    ):
        """
        Args:
            emb_dim: Embedding dimension
            n_chans: Number of channels (for shape validation)
            num_patches: Number of patches per channel
            patch_size: Size of each patch
            trainable: Whether to train the encoder
        """
        super().__init__()

        self.model = CBraModChannelAware(
            in_dim=patch_size,
            out_dim=emb_dim,
            d_model=emb_dim,
            dim_feedforward=800,
            num_patches=num_patches,
            n_layer=12,
            nhead=8
        )

        for param in self.model.parameters():
            param.requires_grad = trainable

        self.num_patches = num_patches
        self.patch_size = patch_size
        self.n_chans = n_chans
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor, channel_names: List[str]) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, P, S)
            channel_names: List of C channel names

        Returns:
            Output tensor of shape (B, C, P, emb_dim)
        """
        B, C, P, S = x.shape
        assert P == self.num_patches and S == self.patch_size, \
            f"Expected (B, C, {self.num_patches}, {self.patch_size}), got {x.shape}"

        return self.model(x, channel_names)


if __name__ == '__main__':
    # Test the module
    print("Testing Channel-Aware CBraMod...")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # TUAB channel names
    channel_names = [
        "EEG A1-REF", "EEG A2-REF", "EEG FP1-REF", "EEG FP2-REF",
        "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
        "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF",
        "EEG T5-REF", "EEG T6-REF", "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF"
    ]

    # Create model
    model = CBraModChannelAware(
        in_dim=200,
        out_dim=200,
        d_model=200,
        dim_feedforward=800,
        num_patches=6,
        n_layer=12,
        nhead=8
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, len(channel_names), 6, 200).to(device)

    print(f"\nInput shape: {x.shape}")
    with torch.no_grad():
        out = model(x, channel_names)
    print(f"Output shape: {out.shape}")

    # Test channel shuffling (should give different embeddings but same output structure)
    print("\n=== Channel Shuffling Test ===")
    import random
    shuffled_names = channel_names.copy()
    random.shuffle(shuffled_names)

    # Create shuffled input
    name_to_idx = {name: i for i, name in enumerate(channel_names)}
    perm = [name_to_idx[name] for name in shuffled_names]
    x_shuffled = x[:, perm, :, :]

    with torch.no_grad():
        out_shuffled = model(x_shuffled, shuffled_names)

    print(f"Original output shape: {out.shape}")
    print(f"Shuffled output shape: {out_shuffled.shape}")

    # The outputs should be different in order but have same structure
    print(f"Outputs are different (expected): {not torch.allclose(out, out_shuffled)}")
