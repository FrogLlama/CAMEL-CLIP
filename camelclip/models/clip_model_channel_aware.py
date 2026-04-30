# Channel-Aware CBraMod-CLIP Model

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Optional, Tuple
import numpy as np

from .cbramod_channel_aware import CBraModChannelAware
import random


# ========================
# Section Dropout Utilities
# ========================

def parse_report_sections(report: str) -> List[str]:
    """
    Split report into sections.

    Report format:
        pathological: abnormal, age: 28, gender: M, CLINICAL HISTORY: History of depression.
        MEDICATIONS: Escitalopram, Quetiapine
        INTRODUCTION: A 20-minute EEG was recorded...
        DESCRIPTION OF THE RECORD: In wakefulness, there is...
        IMPRESSION: No epileptiform discharges or focal abnormalities.
        CLINICAL CORRELATION: Normal EEG does not exclude...

    Returns:
        List of section strings (max 9):
        - pathological: xxx
        - age: xxx
        - gender: xxx
        - CLINICAL HISTORY: xxx
        - MEDICATIONS: xxx
        - INTRODUCTION: xxx
        - DESCRIPTION OF THE RECORD: xxx
        - IMPRESSION: xxx
        - CLINICAL CORRELATION: xxx
    """
    sections = []

    lines = report.strip().split('\n')

    first_line = lines[0] if lines else ""

    patho_match = re.search(r'pathological:\s*(\w+)', first_line)
    if patho_match:
        sections.append(f"pathological: {patho_match.group(1)}")

    age_match = re.search(r'age:\s*(\d+)', first_line)
    if age_match:
        sections.append(f"age: {age_match.group(1)}")

    gender_match = re.search(r'gender:\s*(\w)', first_line)
    if gender_match:
        sections.append(f"gender: {gender_match.group(1)}")

    clinical_match = re.search(r'CLINICAL HISTORY:\s*(.+?)$', first_line)
    if clinical_match:
        sections.append(f"CLINICAL HISTORY: {clinical_match.group(1).strip()}")

    section_keywords = [
        'MEDICATIONS:',
        'INTRODUCTION:',
        'DESCRIPTION OF THE RECORD:',
        'IMPRESSION:',
        'CLINICAL CORRELATION:'
    ]

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        for keyword in section_keywords:
            if line.startswith(keyword):
                sections.append(line)
                break

    return sections


def apply_section_dropout(sections: List[str], drop_prob: float = 0.8) -> str:
    """
    Drop each section independently.

    Args:
        sections: Parsed section list
        drop_prob: Probability of dropping each section (0.8 = ~1.8 remaining out of 9)

    Returns:
        Combined text of remaining sections (separated by newline)
    """
    if not sections:
        return ""

    kept = [s for s in sections if random.random() > drop_prob]

    if not kept:
        kept = [random.choice(sections)]

    return "\n".join(kept)


class TextEncoder(nn.Module):
    """
    ClinicalBERT Text Encoder.
    Supports chunked encoding for memory efficiency.
    """

    def __init__(
        self,
        model_name: str = "medicalai/ClinicalBERT",
        pretrained: bool = True,
        trainable: bool = False,  # Usually frozen for channel-aware
        max_length: int = 512,
    ):
        super().__init__()

        self.model_name = model_name
        self.max_length = max_length
        self.trainable = trainable

        if pretrained:
            self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        else:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name)
            self.model = AutoModel.from_config(config)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        for param in self.model.parameters():
            param.requires_grad = trainable

        # Set eval mode for frozen text encoder to avoid Lightning warning
        if not trainable:
            self.model.eval()

    def train(self, mode: bool = True):
        """Override train to keep frozen text encoder in eval mode."""
        super().train(mode)
        if not self.trainable:
            self.model.eval()
        return self

    def forward(self, text_batch: List[str]) -> torch.Tensor:
        """
        Encode a batch of texts.

        Args:
            text_batch: List of B strings

        Returns:
            Tensor of shape (B, 768)
        """
        device = next(self.model.parameters()).device

        encoded = self.tokenizer(
            text_batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.max_length,
        )

        input_ids = encoded.input_ids.to(device)
        attention_mask = encoded.attention_mask.to(device)

        if self.trainable:
            outputs = self.model(input_ids, attention_mask=attention_mask)
        else:
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask)

        # Use [CLS] token embedding
        embs = outputs.last_hidden_state[:, 0, :]  # (B, 768)

        return embs


class AttentionPooling(nn.Module):
    """Attention-based pooling over patches."""

    def __init__(self, input_dim: int, num_heads: int = 4):
        super().__init__()

        self.query = nn.Parameter(torch.randn(1, 1, input_dim))
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N_tokens, D)

        Returns:
            (B, D)
        """
        B = x.shape[0]
        query = self.query.expand(B, -1, -1)  # (B, 1, D)

        output, _ = self.multihead_attn(query, x, x)  # (B, 1, D)

        return output.squeeze(1)  # (B, D)


class EEGBranchChannelAware(nn.Module):
    """
    Channel-Aware EEG Branch.

    Input: (B, C, P, patch_size)
    Output: (B, C×per_channel_dim)
    """

    def __init__(
        self,
        d_model: int = 200,
        per_channel_dim: int = 32,
        num_patches: int = 6,
        patch_size: int = 200,
        n_layer: int = 12,
        trainable: bool = True,
    ):
        super().__init__()

        self.per_channel_dim = per_channel_dim
        self.d_model = d_model

        # Channel-Aware CBraMod Encoder
        self.encoder = CBraModChannelAware(
            in_dim=patch_size,
            out_dim=d_model,
            d_model=d_model,
            dim_feedforward=800,
            num_patches=num_patches,
            n_layer=n_layer,
            nhead=8
        )

        self.encoder_trainable = trainable
        for param in self.encoder.parameters():
            param.requires_grad = trainable

        # Set eval mode for frozen EEG encoder
        if not trainable:
            self.encoder.eval()

        # Attention pooling over patches (per channel)
        self.patch_pooling = AttentionPooling(d_model, num_heads=4)

        # Project to per-channel dimension
        self.channel_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, per_channel_dim),
        )

    def train(self, mode: bool = True):
        """Override train to keep frozen EEG encoder in eval mode."""
        super().train(mode)
        if not self.encoder_trainable:
            self.encoder.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        channel_names: List[List[str]],
        return_channel_embs: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, P, patch_size) - all samples have same channels
            channel_names: List of B samples, each with same C channel names
            return_channel_embs: If True, also return channel-wise normalized embeddings

        Returns:
            If return_channel_embs=False:
                (B, C×per_channel_dim) - full normalized embedding
            If return_channel_embs=True:
                Tuple of:
                    (B, C×per_channel_dim) - full normalized embedding
                    (B, C, per_channel_dim) - channel-wise normalized embeddings
        """
        B, C, P, patch_size = x.shape

        # All samples in batch have same channel names (batch-level dropout)
        # Use first sample's channel names for encoding
        names = channel_names[0]

        # Encode: (B, C, P, patch_size) -> (B, C, P, d_model)
        feats = self.encoder(x, names)

        # Pool patches per channel: (B, C, P, D) -> (B, C, D)
        # Reshape to merge batch and channel: (B*C, P, D)
        feats_merged = feats.view(B * C, P, self.d_model)
        pooled = self.patch_pooling(feats_merged)  # (B*C, D)
        pooled = pooled.view(B, C, self.d_model)  # (B, C, D)

        # Project to per-channel dimension: (B, C, D) -> (B, C, per_channel_dim)
        channel_embs = self.channel_proj(pooled)

        # Full embedding: flatten and normalize
        eeg_emb_full = F.normalize(channel_embs.view(B, -1), p=2, dim=-1)  # (B, C×per_channel_dim)

        if return_channel_embs:
            # Channel-wise normalized embeddings for Loss 2
            channel_embs_normed = F.normalize(channel_embs, p=2, dim=-1)  # (B, C, per_channel_dim)
            return eeg_emb_full, channel_embs_normed

        return eeg_emb_full


class EEGBranchChannelAwareWithGlobal(nn.Module):
    """
    Channel-Aware EEG Branch with Global Embedding.

    Input: (B, C, P, patch_size)
    Output: (B, C×per_channel_dim + global_dim)

    Global embedding is generated by Attention Pooling at d_model(200d) before channel_proj.
    Learn richer interactions between channels.
    """

    def __init__(
        self,
        d_model: int = 200,
        per_channel_dim: int = 32,
        global_dim: int = 64,
        num_patches: int = 6,
        patch_size: int = 200,
        n_layer: int = 12,
        trainable: bool = True,
    ):
        super().__init__()

        self.per_channel_dim = per_channel_dim
        self.global_dim = global_dim
        self.d_model = d_model

        # Channel-Aware CBraMod Encoder
        self.encoder = CBraModChannelAware(
            in_dim=patch_size,
            out_dim=d_model,
            d_model=d_model,
            dim_feedforward=800,
            num_patches=num_patches,
            n_layer=n_layer,
            nhead=8
        )

        self.encoder_trainable = trainable
        for param in self.encoder.parameters():
            param.requires_grad = trainable

        # Set eval mode for frozen EEG encoder
        if not trainable:
            self.encoder.eval()

        # Attention pooling over patches (per channel)
        self.patch_pooling = AttentionPooling(d_model, num_heads=4)

        # Project to per-channel dimension
        self.channel_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, per_channel_dim),
        )

        # Global pooling over channels (at d_model level, before channel_proj)
        self.global_pooling = AttentionPooling(d_model, num_heads=4)

        # Project global embedding
        self.global_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, global_dim),
        )

    def train(self, mode: bool = True):
        """Override train to keep frozen EEG encoder in eval mode."""
        super().train(mode)
        if not self.encoder_trainable:
            self.encoder.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        channel_names: List[List[str]],
        return_channel_embs: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, P, patch_size) - all samples have same channels
            channel_names: List of B samples, each with same C channel names
            return_channel_embs: If True, also return channel-wise normalized embeddings

        Returns:
            If return_channel_embs=False:
                (B, C×per_channel_dim + global_dim) - full normalized embedding
            If return_channel_embs=True:
                Tuple of:
                    (B, C×per_channel_dim + global_dim) - full normalized embedding
                    (B, C, per_channel_dim) - channel-wise normalized embeddings (Global )
        """
        B, C, P, patch_size = x.shape

        # All samples in batch have same channel names (batch-level dropout)
        # Use first sample's channel names for encoding
        names = channel_names[0]

        # Encode: (B, C, P, patch_size) -> (B, C, P, d_model)
        feats = self.encoder(x, names)

        # Pool patches per channel: (B, C, P, D) -> (B, C, D)
        # Reshape to merge batch and channel: (B*C, P, D)
        feats_merged = feats.view(B * C, P, self.d_model)
        pooled = self.patch_pooling(feats_merged)  # (B*C, D)
        pooled = pooled.view(B, C, self.d_model)  # (B, C, d_model=200)

        # Project to per-channel dimension: (B, C, D) -> (B, C, per_channel_dim)
        channel_embs = self.channel_proj(pooled)  # (B, C, per_channel_dim=32)

        # Global embedding: pooling at d_model level (before channel_proj)
        global_pooled = self.global_pooling(pooled)  # (B, d_model=200)
        global_emb = self.global_proj(global_pooled)  # (B, global_dim=64)

        # Concat: global embedding (fixed position) + channel embeddings
        full_emb = torch.cat([
            global_emb,
            channel_embs.view(B, -1),   # (B, C×per_channel_dim)
        ], dim=-1)
        full_emb = F.normalize(full_emb, p=2, dim=-1)

        if return_channel_embs:
            channel_embs_normed = F.normalize(channel_embs, p=2, dim=-1)  # (B, C, per_channel_dim)
            return full_emb, channel_embs_normed

        return full_emb


class TextBranchChannelAware(nn.Module):
    """
    Channel-Aware Text Branch.

    Input: List of B samples, each with C texts
    Output: (B, C×per_channel_dim)

    When text encoder is frozen, caches pre-projection embeddings for each unique text.
    """

    def __init__(
        self,
        text_dim: int = 768,
        per_channel_dim: int = 32,
        model_name: str = "medicalai/ClinicalBERT",
        trainable: bool = False,
        chunk_size: int = 512,
    ):
        super().__init__()

        self.per_channel_dim = per_channel_dim
        self.chunk_size = chunk_size
        self.text_dim = text_dim

        # Text encoder (usually frozen)
        self.text_encoder = TextEncoder(
            model_name=model_name,
            pretrained=True,
            trainable=trainable,
        )

        # Project to per-channel dimension
        self.channel_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(text_dim // 2, per_channel_dim),
        )

        # Cache for frozen text encoder (text -> pre-projection embedding)
        self._text_cache: Dict[str, torch.Tensor] = {}
        self._cache_enabled = not trainable
        self._text_trainable = trainable

    def train(self, mode: bool = True):
        """Override train to keep frozen text encoder in eval mode."""
        super().train(mode)
        if not self._text_trainable:
            self.text_encoder.eval()
        return self

    def clear_cache(self):
        """Clear the text embedding cache."""
        self._text_cache.clear()

    def _get_cached_embeddings(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """
        Get text embeddings, using cache for previously seen texts.

        Args:
            texts: List of N texts
            device: Target device for embeddings

        Returns:
            Tensor of shape (N, text_dim)
        """
        # Separate cached and uncached texts
        uncached_texts = []
        uncached_indices = []

        for i, text in enumerate(texts):
            if text not in self._text_cache:
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Encode uncached texts
        if uncached_texts:
            # Chunked encoding for memory efficiency
            new_embs = []
            for j in range(0, len(uncached_texts), self.chunk_size):
                chunk = uncached_texts[j:j + self.chunk_size]
                chunk_embs = self.text_encoder(chunk)  # (chunk_size, 768)
                new_embs.append(chunk_embs)

            new_embs = torch.cat(new_embs, dim=0)  # (num_uncached, 768)

            # Store in cache (detach and move to CPU for memory efficiency)
            for idx, text in enumerate(uncached_texts):
                self._text_cache[text] = new_embs[idx].detach().cpu()

        # Build result tensor from cache
        result = torch.zeros(len(texts), self.text_dim, device=device)
        for i, text in enumerate(texts):
            result[i] = self._text_cache[text].to(device)

        return result

    def forward(
        self,
        channel_texts: List[List[str]],
    ) -> torch.Tensor:
        """
        Args:
            channel_texts: List of B samples, each containing C texts
                          channel_texts[b][c] = text for sample b, channel c
                          All samples have same number of channels.

        Returns:
            (B, C×per_channel_dim)
        """
        B = len(channel_texts)
        C = len(channel_texts[0])
        device = next(self.channel_proj.parameters()).device

        # Flatten all texts for batch encoding
        # channel_texts[b][c] -> all_texts[b*C + c]
        all_texts = []
        for b in range(B):
            all_texts.extend(channel_texts[b])

        # Encode all texts at once (using cache if enabled)
        if self._cache_enabled:
            all_embs = self._get_cached_embeddings(all_texts, device)  # (B*C, 768)
        else:
            all_embs = []
            for i in range(0, len(all_texts), self.chunk_size):
                chunk = all_texts[i:i + self.chunk_size]
                chunk_embs = self.text_encoder(chunk)
                all_embs.append(chunk_embs)
            all_embs = torch.cat(all_embs, dim=0)  # (B*C, 768)

        # Reshape to (B, C, 768)
        text_embs = all_embs.view(B, C, self.text_dim)

        # Project to per-channel dimension: (B, C, 768) -> (B, C, per_channel_dim)
        channel_embs = self.channel_proj(text_embs)

        # Flatten: (B, C, per_channel_dim) -> (B, C×per_channel_dim)
        text_emb = channel_embs.view(B, -1)

        # Normalize
        text_emb = F.normalize(text_emb, p=2, dim=-1)

        return text_emb


class TextBranchChannelAwareSeparate(nn.Module):
    """
    Channel-Aware Text Branch with Separate Encoding.

    Separate encoding of Report and Channel Info, followed by FC Layer fusion.
    - Report: 1  (768d)
    - Channel Info: C  ( 768d,  )
    - Fusion: concat(report, channel_info) -> FC -> per_channel_dim
    - Section Dropout: Report     dropout (  )

    Input:
        - reports: List of B report strings
        - channel_infos: List of B samples, each with C channel info strings

    Output: (B, C×per_channel_dim)
    """

    def __init__(
        self,
        text_dim: int = 768,
        per_channel_dim: int = 32,
        model_name: str = "medicalai/ClinicalBERT",
        trainable: bool = False,
        chunk_size: int = 512,
        section_drop_prob: float = 0.0,
    ):
        super().__init__()

        self.per_channel_dim = per_channel_dim
        self.chunk_size = chunk_size
        self.text_dim = text_dim
        self._text_trainable = trainable
        self.section_drop_prob = section_drop_prob

        # Shared text encoder (usually frozen)
        self.text_encoder = TextEncoder(
            model_name=model_name,
            pretrained=True,
            trainable=trainable,
        )

        # Fusion FC: concat(report_emb, channel_emb) -> per_channel_dim
        # Input: text_dim * 2 (768 + 768 = 1536)
        self.fusion_fc = nn.Sequential(
            nn.Linear(text_dim * 2, text_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(text_dim, per_channel_dim),
        )

        # Caches for frozen text encoder
        self._report_cache: Dict[str, torch.Tensor] = {}
        self._channel_cache: Dict[str, torch.Tensor] = {}  # Channel info is static
        self._cache_enabled = not trainable

    def train(self, mode: bool = True):
        """Override train to keep frozen text encoder in eval mode."""
        super().train(mode)
        if not self._text_trainable:
            self.text_encoder.eval()
        return self

    def clear_cache(self):
        """Clear all caches."""
        self._report_cache.clear()
        self._channel_cache.clear()

    def clear_report_cache(self):
        """Clear only report cache (channel cache can be kept)."""
        self._report_cache.clear()

    def _apply_section_dropout(self, report: str) -> str:
        """Report section dropout ."""
        sections = parse_report_sections(report)
        return apply_section_dropout(sections, self.section_drop_prob)

    def _encode_texts(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """
        Encode texts using shared text encoder.
        Uses chunked encoding for memory efficiency.

        Args:
            texts: List of N texts
            device: Target device

        Returns:
            Tensor of shape (N, text_dim)
        """
        if not texts:
            return torch.zeros(0, self.text_dim, device=device)

        all_embs = []
        for i in range(0, len(texts), self.chunk_size):
            chunk = texts[i:i + self.chunk_size]
            if self._text_trainable:
                chunk_embs = self.text_encoder(chunk)
            else:
                with torch.no_grad():
                    chunk_embs = self.text_encoder(chunk)
            all_embs.append(chunk_embs)

        return torch.cat(all_embs, dim=0)  # (N, text_dim)

    def _get_cached_report_embeddings(
        self, reports: List[str], device: torch.device
    ) -> torch.Tensor:
        """
        Get report embeddings using cache.

        Args:
            reports: List of B report strings
            device: Target device

        Returns:
            Tensor of shape (B, text_dim)
        """
        uncached_reports = []
        uncached_indices = []

        for i, report in enumerate(reports):
            if report not in self._report_cache:
                uncached_reports.append(report)
                uncached_indices.append(i)

        # Encode uncached reports
        if uncached_reports:
            new_embs = self._encode_texts(uncached_reports, device)
            for idx, report in enumerate(uncached_reports):
                self._report_cache[report] = new_embs[idx].detach().cpu()

        # Build result from cache
        result = torch.zeros(len(reports), self.text_dim, device=device)
        for i, report in enumerate(reports):
            result[i] = self._report_cache[report].to(device)

        return result

    def _get_cached_channel_embeddings(
        self, channel_infos: List[str], device: torch.device
    ) -> torch.Tensor:
        """
        Get channel info embeddings using cache.
        Channel info is static, so cache is very effective.

        Args:
            channel_infos: List of C channel info strings
            device: Target device

        Returns:
            Tensor of shape (C, text_dim)
        """
        uncached_infos = []
        uncached_indices = []

        for i, info in enumerate(channel_infos):
            if info not in self._channel_cache:
                uncached_infos.append(info)
                uncached_indices.append(i)

        # Encode uncached channel infos
        if uncached_infos:
            new_embs = self._encode_texts(uncached_infos, device)
            for idx, info in enumerate(uncached_infos):
                self._channel_cache[info] = new_embs[idx].detach().cpu()

        # Build result from cache
        result = torch.zeros(len(channel_infos), self.text_dim, device=device)
        for i, info in enumerate(channel_infos):
            result[i] = self._channel_cache[info].to(device)

        return result

    def forward(
        self,
        reports: List[str],
        channel_infos: List[List[str]],
        return_channel_embs: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass with separate report and channel info encoding.

        Args:
            reports: List of B report strings
            channel_infos: List of B samples, each with C channel info strings
                          channel_infos[b][c] = info for sample b, channel c
                          All samples have same C channel names.
            return_channel_embs: If True, also return channel-wise normalized embeddings

        Returns:
            If return_channel_embs=False:
                (B, C×per_channel_dim) - full normalized embedding
            If return_channel_embs=True:
                Tuple of:
                    (B, C×per_channel_dim) - full normalized embedding
                    (B, C, per_channel_dim) - channel-wise normalized embeddings
        """
        B = len(reports)
        C = len(channel_infos[0])
        device = next(self.fusion_fc.parameters()).device

        if self.section_drop_prob > 0 and self.training:
            reports = [self._apply_section_dropout(r) for r in reports]

        if self._cache_enabled:
            report_embs = self._get_cached_report_embeddings(reports, device)  # (B, 768)
        else:
            report_embs = self._encode_texts(reports, device)  # (B, 768)

        # So we only need to encode C unique channel infos
        unique_channel_infos = channel_infos[0]  # First sample's channel infos

        if self._cache_enabled:
            channel_embs = self._get_cached_channel_embeddings(
                unique_channel_infos, device
            )  # (C, 768)
        else:
            channel_embs = self._encode_texts(unique_channel_infos, device)  # (C, 768)

        # 3. Expand report embeddings for each channel
        # report_embs: (B, 768) -> (B, C, 768)
        report_expanded = report_embs.unsqueeze(1).expand(-1, C, -1)

        # 4. Expand channel embeddings for each batch
        # channel_embs: (C, 768) -> (B, C, 768)
        channel_expanded = channel_embs.unsqueeze(0).expand(B, -1, -1)

        # 5. Concatenate and fuse
        # combined: (B, C, 1536)
        combined = torch.cat([report_expanded, channel_expanded], dim=-1)

        # 6. Apply fusion FC
        # (B, C, 1536) -> (B, C, per_channel_dim)
        channel_output = self.fusion_fc(combined)

        # Full embedding: flatten and normalize
        text_emb_full = F.normalize(channel_output.view(B, -1), p=2, dim=-1)  # (B, C×per_channel_dim)

        if return_channel_embs:
            # Channel-wise normalized embeddings for Loss 2
            channel_output_normed = F.normalize(channel_output, p=2, dim=-1)  # (B, C, per_channel_dim)
            return text_emb_full, channel_output_normed

        return text_emb_full

    def get_ensemble_prototype(
        self,
        reports: List[str],
        channel_infos: List[str],
    ) -> torch.Tensor:
        """
        Generate ensemble prototype by averaging report embeddings first,
        then fusing with channel info.

        This is more semantically meaningful for prototype generation:
        1. Encode all reports → average embeddings → single report prototype
        2. Encode channel infos (once, cached)
        3. Fuse averaged report with each channel → final prototype

        Args:
            reports: List of N report strings (synthetic reports for one class)
            channel_infos: List of C channel info strings (same for all reports)

        Returns:
            Prototype tensor of shape (C×per_channel_dim,)
        """
        if not reports:
            raise ValueError("At least one report is required")

        C = len(channel_infos)
        device = next(self.fusion_fc.parameters()).device

        # 1. Encode all reports
        if self._cache_enabled:
            report_embs = self._get_cached_report_embeddings(reports, device)  # (N, 768)
        else:
            report_embs = self._encode_texts(reports, device)  # (N, 768)

        # 2. Average report embeddings to get single prototype embedding
        avg_report_emb = report_embs.mean(dim=0)  # (768,)

        # 3. Encode channel infos (cached)
        if self._cache_enabled:
            channel_embs = self._get_cached_channel_embeddings(
                channel_infos, device
            )  # (C, 768)
        else:
            channel_embs = self._encode_texts(channel_infos, device)  # (C, 768)

        # 4. Expand averaged report embedding for each channel
        # avg_report_emb: (768,) -> (C, 768)
        report_expanded = avg_report_emb.unsqueeze(0).expand(C, -1)

        # 5. Concatenate and fuse
        # combined: (C, 1536)
        combined = torch.cat([report_expanded, channel_embs], dim=-1)

        # 6. Apply fusion FC
        # (C, 1536) -> (C, per_channel_dim)
        channel_output = self.fusion_fc(combined)

        # 7. Flatten: (C, per_channel_dim) -> (C×per_channel_dim,)
        prototype = channel_output.view(-1)

        # 8. Normalize
        prototype = F.normalize(prototype, dim=-1)

        return prototype


class TextBranchChannelAwareSeparateWithGlobal(nn.Module):
    """
    Channel-Aware Text Branch with Separate Encoding and Global Embedding.

    Separate encoding of Report and Channel Info, followed by FC Layer fusion.
    Global embedding Report-only projection  (     /).

    Input:
        - reports: List of B report strings
        - channel_infos: List of B samples, each with C channel info strings

    Output: (B, C×per_channel_dim + global_dim)
    """

    def __init__(
        self,
        text_dim: int = 768,
        per_channel_dim: int = 32,
        global_dim: int = 64,
        model_name: str = "medicalai/ClinicalBERT",
        trainable: bool = False,
        chunk_size: int = 512,
        section_drop_prob: float = 0.0,
    ):
        super().__init__()

        self.per_channel_dim = per_channel_dim
        self.global_dim = global_dim
        self.chunk_size = chunk_size
        self.text_dim = text_dim
        self._text_trainable = trainable
        self.section_drop_prob = section_drop_prob

        # Shared text encoder (usually frozen)
        self.text_encoder = TextEncoder(
            model_name=model_name,
            pretrained=True,
            trainable=trainable,
        )

        # Fusion FC: concat(report_emb, channel_emb) -> per_channel_dim
        self.fusion_fc = nn.Sequential(
            nn.Linear(text_dim * 2, text_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(text_dim, per_channel_dim),
        )

        # Report-only projection for global embedding
        self.report_global_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(text_dim // 2, global_dim),
        )

        # Caches for frozen text encoder
        self._report_cache: Dict[str, torch.Tensor] = {}
        self._channel_cache: Dict[str, torch.Tensor] = {}
        self._cache_enabled = not trainable

    def train(self, mode: bool = True):
        """Override train to keep frozen text encoder in eval mode."""
        super().train(mode)
        if not self._text_trainable:
            self.text_encoder.eval()
        return self

    def clear_cache(self):
        """Clear all caches."""
        self._report_cache.clear()
        self._channel_cache.clear()

    def clear_report_cache(self):
        """Clear only report cache (channel cache can be kept)."""
        self._report_cache.clear()

    def _apply_section_dropout(self, report: str) -> str:
        """Report section dropout ."""
        sections = parse_report_sections(report)
        return apply_section_dropout(sections, self.section_drop_prob)

    def _encode_texts(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """Encode texts using shared text encoder."""
        if not texts:
            return torch.zeros(0, self.text_dim, device=device)

        all_embs = []
        for i in range(0, len(texts), self.chunk_size):
            chunk = texts[i:i + self.chunk_size]
            if self._text_trainable:
                chunk_embs = self.text_encoder(chunk)
            else:
                with torch.no_grad():
                    chunk_embs = self.text_encoder(chunk)
            all_embs.append(chunk_embs)

        return torch.cat(all_embs, dim=0)

    def _get_cached_report_embeddings(
        self, reports: List[str], device: torch.device
    ) -> torch.Tensor:
        """Get report embeddings using cache."""
        uncached_reports = []
        uncached_indices = []

        for i, report in enumerate(reports):
            if report not in self._report_cache:
                uncached_reports.append(report)
                uncached_indices.append(i)

        if uncached_reports:
            new_embs = self._encode_texts(uncached_reports, device)
            for idx, report in enumerate(uncached_reports):
                self._report_cache[report] = new_embs[idx].detach().cpu()

        result = torch.zeros(len(reports), self.text_dim, device=device)
        for i, report in enumerate(reports):
            result[i] = self._report_cache[report].to(device)

        return result

    def _get_cached_channel_embeddings(
        self, channel_infos: List[str], device: torch.device
    ) -> torch.Tensor:
        """Get channel info embeddings using cache."""
        uncached_infos = []
        uncached_indices = []

        for i, info in enumerate(channel_infos):
            if info not in self._channel_cache:
                uncached_infos.append(info)
                uncached_indices.append(i)

        if uncached_infos:
            new_embs = self._encode_texts(uncached_infos, device)
            for idx, info in enumerate(uncached_infos):
                self._channel_cache[info] = new_embs[idx].detach().cpu()

        result = torch.zeros(len(channel_infos), self.text_dim, device=device)
        for i, info in enumerate(channel_infos):
            result[i] = self._channel_cache[info].to(device)

        return result

    def forward(
        self,
        reports: List[str],
        channel_infos: List[List[str]],
        return_channel_embs: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass with separate report and channel info encoding.

        Args:
            reports: List of B report strings
            channel_infos: List of B samples, each with C channel info strings
            return_channel_embs: If True, also return channel-wise normalized embeddings

        Returns:
            If return_channel_embs=False:
                (B, C×per_channel_dim + global_dim) - full normalized embedding
            If return_channel_embs=True:
                Tuple of:
                    (B, C×per_channel_dim + global_dim) - full normalized embedding
                    (B, C, per_channel_dim) - channel-wise normalized embeddings (Global )
        """
        B = len(reports)
        C = len(channel_infos[0])
        device = next(self.fusion_fc.parameters()).device

        # Section Dropout (training mode only)
        if self.section_drop_prob > 0 and self.training:
            reports = [self._apply_section_dropout(r) for r in reports]

        # 1. Encode reports
        if self._cache_enabled:
            report_embs = self._get_cached_report_embeddings(reports, device)  # (B, 768)
        else:
            report_embs = self._encode_texts(reports, device)  # (B, 768)

        # 2. Encode channel infos
        unique_channel_infos = channel_infos[0]
        if self._cache_enabled:
            channel_embs = self._get_cached_channel_embeddings(unique_channel_infos, device)  # (C, 768)
        else:
            channel_embs = self._encode_texts(unique_channel_infos, device)  # (C, 768)

        # 3. Expand and fuse for channel embeddings
        report_expanded = report_embs.unsqueeze(1).expand(-1, C, -1)  # (B, C, 768)
        channel_expanded = channel_embs.unsqueeze(0).expand(B, -1, -1)  # (B, C, 768)
        combined = torch.cat([report_expanded, channel_expanded], dim=-1)  # (B, C, 1536)
        channel_output = self.fusion_fc(combined)  # (B, C, per_channel_dim)

        # 4. Global embedding: Report-only projection
        global_emb = self.report_global_proj(report_embs)  # (B, global_dim)

        # 5. Concat: global embedding (fixed position) + channel embeddings
        full_emb = torch.cat([
            global_emb,
            channel_output.view(B, -1),   # (B, C×per_channel_dim)
        ], dim=-1)
        full_emb = F.normalize(full_emb, p=2, dim=-1)

        if return_channel_embs:
            channel_output_normed = F.normalize(channel_output, p=2, dim=-1)  # (B, C, per_channel_dim)
            return full_emb, channel_output_normed

        return full_emb

    def get_ensemble_prototype(
        self,
        reports: List[str],
        channel_infos: List[str],
    ) -> torch.Tensor:
        """
        Generate ensemble prototype with global embedding.

        1. Encode all reports → average embeddings
        2. Encode channel infos (cached)
        3. Fuse averaged report with each channel
        4. Generate global embedding from averaged report
        5. Concat and normalize

        Args:
            reports: List of N report strings (synthetic reports for one class)
            channel_infos: List of C channel info strings

        Returns:
            Prototype tensor of shape (C×per_channel_dim + global_dim,)
        """
        if not reports:
            raise ValueError("At least one report is required")

        C = len(channel_infos)
        device = next(self.fusion_fc.parameters()).device

        # 1. Encode all reports
        if self._cache_enabled:
            report_embs = self._get_cached_report_embeddings(reports, device)  # (N, 768)
        else:
            report_embs = self._encode_texts(reports, device)  # (N, 768)

        # 2. Average report embeddings
        avg_report_emb = report_embs.mean(dim=0)  # (768,)

        # 3. Encode channel infos
        if self._cache_enabled:
            channel_embs = self._get_cached_channel_embeddings(channel_infos, device)  # (C, 768)
        else:
            channel_embs = self._encode_texts(channel_infos, device)  # (C, 768)

        # 4. Fuse for channel embeddings
        report_expanded = avg_report_emb.unsqueeze(0).expand(C, -1)  # (C, 768)
        combined = torch.cat([report_expanded, channel_embs], dim=-1)  # (C, 1536)
        channel_output = self.fusion_fc(combined)  # (C, per_channel_dim)

        # 5. Global embedding from averaged report
        global_emb = self.report_global_proj(avg_report_emb)  # (global_dim,)

        prototype = torch.cat([
            global_emb,
            channel_output.view(-1),   # (C×per_channel_dim,)
        ], dim=-1)
        prototype = F.normalize(prototype, dim=-1)

        return prototype


class CBraModCLIPChannelAware(pl.LightningModule):
    """
    Channel-Aware CBraMod-CLIP Model.

    Key features:
    - Channel-order independent via channel name embeddings
    - Per-channel embeddings (C×32 dimensions)
    - Variable embedding dimension based on number of channels
    """

    def __init__(
        self,
        # EEG Encoder
        eeg_emb_dim: int = 200,
        eeg_num_patches: int = 6,
        eeg_patch_size: int = 200,
        eeg_n_layer: int = 12,
        eeg_trainable: bool = True,
        # Text Encoder
        text_model_name: str = "medicalai/ClinicalBERT",
        text_trainable: bool = False,
        # Channel-Aware
        per_channel_dim: int = 32,
        text_chunk_size: int = 512,
        # Training
        lr: float = 1e-4,
        lr_eeg_frac: float = 0.5,
        weight_decay: float = 1e-4,
        temperature: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.lr_eeg = lr * lr_eeg_frac
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.per_channel_dim = per_channel_dim

        # EEG Branch
        self.eeg_branch = EEGBranchChannelAware(
            d_model=eeg_emb_dim,
            per_channel_dim=per_channel_dim,
            num_patches=eeg_num_patches,
            patch_size=eeg_patch_size,
            n_layer=eeg_n_layer,
            trainable=eeg_trainable,
        )

        # Text Branch
        self.text_branch = TextBranchChannelAware(
            text_dim=768,
            per_channel_dim=per_channel_dim,
            model_name=text_model_name,
            trainable=text_trainable,
            chunk_size=text_chunk_size,
        )

    def clear_text_cache(self):
        """Clear the text embedding cache."""
        self.text_branch.clear_cache()

    def get_text_cache_size(self) -> int:
        """Get the number of cached text embeddings."""
        return len(self.text_branch._text_cache)

    def forward(
        self,
        eeg_batch: torch.Tensor,
        channel_texts: List[List[str]],
        channel_names: List[List[str]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            eeg_batch: (B, C, P, patch_size) - all samples have same channels
            channel_texts: List of B samples, each with C texts
            channel_names: List of B samples, each with C channel names

        Returns:
            eeg_emb: (B, C×per_channel_dim)
            text_emb: (B, C×per_channel_dim)
        """
        eeg_emb = self.eeg_branch(eeg_batch, channel_names)
        text_emb = self.text_branch(channel_texts)

        return eeg_emb, text_emb

    @staticmethod
    def get_duplicate_report_mask(channel_texts: List[List[str]]) -> torch.Tensor:
        """
        Create a mask for duplicate reports in a batch.

        Since channel shuffling is deterministic per report, samples with the same
        report will have identical channel_texts. We use the first channel's text
        to identify duplicates.

        Args:
            channel_texts: List of B samples, each with C channel texts

        Returns:
            mask: (B, B) boolean tensor where mask[i,j]=True if reports are same and i!=j
        """
        B = len(channel_texts)
        mask = torch.zeros(B, B, dtype=torch.bool)

        # Use first channel's text as identifier (all channels share same report)
        reports = [channel_texts[b][0] for b in range(B)]

        # Compare all pairs
        for i in range(B):
            for j in range(B):
                if i != j and reports[i] == reports[j]:
                    mask[i, j] = True

        return mask

    def multi_positive_contrastive_loss(
        self,
        logits: torch.Tensor,
        duplicate_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Contrastive loss with multiple positives per sample.

        For each sample i, positives include:
        - The diagonal entry (i, i) - the matched pair
        - All entries (i, j) where duplicate_mask[i, j] = True (same report)

        Args:
            logits: (B, B) similarity matrix / temperature
            duplicate_mask: (B, B) boolean mask for duplicates

        Returns:
            loss: scalar tensor
        """
        B = logits.shape[0]
        device = logits.device

        # Create positive mask: diagonal + duplicates
        positive_mask = torch.eye(B, device=device, dtype=torch.bool)
        if duplicate_mask is not None:
            positive_mask = positive_mask | duplicate_mask.to(device)

        # Compute log probabilities
        log_probs = F.log_softmax(logits, dim=1)

        # For each sample, average log probabilities of all positives
        losses = []
        for i in range(B):
            pos_mask_i = positive_mask[i]
            num_positives = pos_mask_i.sum().float()

            if num_positives > 0:
                # Average log prob over all positives
                loss_i = -log_probs[i][pos_mask_i].mean()
                losses.append(loss_i)

        if len(losses) > 0:
            loss = torch.stack(losses).mean()
        else:
            loss = torch.tensor(0.0, device=device)

        return loss

    def contrastive_loss(
        self,
        eeg_emb: torch.Tensor,
        text_emb: torch.Tensor,
        duplicate_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Symmetric contrastive loss (InfoNCE) with duplicate report masking.

        Args:
            eeg_emb: (B, D)
            text_emb: (B, D)
            duplicate_mask: (B, B) boolean mask for duplicate reports (optional)

        Returns:
            loss: scalar tensor
        """
        # Similarity matrix
        logits = (eeg_emb @ text_emb.T) / self.temperature  # (B, B)
        B = eeg_emb.shape[0]

        if duplicate_mask is not None and duplicate_mask.any():
            # Use multi-positive contrastive loss when duplicates exist
            loss_eeg = self.multi_positive_contrastive_loss(logits, duplicate_mask)
            loss_text = self.multi_positive_contrastive_loss(logits.T, duplicate_mask)
        else:
            # Standard InfoNCE when no duplicates
            targets = torch.arange(B).to(logits.device)
            loss_eeg = F.cross_entropy(logits, targets)
            loss_text = F.cross_entropy(logits.T, targets)

        return (loss_eeg + loss_text) / 2

    def training_step(self, batch, batch_idx):
        eeg_batch, channel_texts, channel_names, sample_ids = batch
        batch_size = eeg_batch.shape[0]
        num_channels = eeg_batch.shape[1]

        eeg_emb, text_emb = self(eeg_batch, channel_texts, channel_names)

        # Get duplicate report mask for multi-positive contrastive loss
        duplicate_mask = self.get_duplicate_report_mask(channel_texts)
        loss = self.contrastive_loss(eeg_emb, text_emb, duplicate_mask)

        # Logging
        self.log("train/loss", loss, prog_bar=True, batch_size=batch_size)

        # Log duplicate count and channel info
        num_duplicates = duplicate_mask.sum().item() // 2  # Divide by 2 since symmetric
        self.log("train/num_duplicate_pairs", float(num_duplicates), batch_size=batch_size)
        self.log("train/num_channels", float(num_channels), batch_size=batch_size)

        # Log embedding statistics (less frequently)
        if batch_idx % 100 == 0:
            self.log("train/eeg_norm", eeg_emb.norm(dim=-1).mean(), batch_size=batch_size)
            self.log("train/text_norm", text_emb.norm(dim=-1).mean(), batch_size=batch_size)
            # Log cache size if enabled
            if self.text_branch._cache_enabled:
                self.log("train/text_cache_size", float(self.get_text_cache_size()), batch_size=batch_size)

        return loss

    def validation_step(self, batch, batch_idx):
        eeg_batch, channel_texts, channel_names, sample_ids = batch
        batch_size = eeg_batch.shape[0]

        eeg_emb, text_emb = self(eeg_batch, channel_texts, channel_names)

        # Get duplicate report mask for multi-positive contrastive loss
        duplicate_mask = self.get_duplicate_report_mask(channel_texts)
        loss = self.contrastive_loss(eeg_emb, text_emb, duplicate_mask)

        self.log("val/loss", loss, prog_bar=True, batch_size=batch_size)

        return loss

    def configure_optimizers(self):
        # Separate learning rates
        eeg_params = list(self.eeg_branch.parameters())
        text_proj_params = list(self.text_branch.channel_proj.parameters())

        # Text encoder is usually frozen, but include if trainable
        if self.text_branch.text_encoder.trainable:
            text_encoder_params = list(self.text_branch.text_encoder.parameters())
        else:
            text_encoder_params = []

        param_groups = [
            {'params': eeg_params, 'lr': self.lr_eeg},
            {'params': text_proj_params, 'lr': self.lr},
        ]

        if text_encoder_params:
            param_groups.append({
                'params': text_encoder_params,
                'lr': self.lr * 0.01  # Very small LR for text encoder
            })

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/loss',
                'interval': 'epoch',
                'frequency': 1,
            }
        }


class CBraModCLIPChannelAwareSeparate(pl.LightningModule):
    """
    Channel-Aware CBraMod-CLIP Model with Separate Encoding.

    Key features:
    - Report Channel Info  
    - Report: 1  → 768d
    - Channel Info: C  ( ) → C × 768d
    - Fusion FC: concat(report, channel) → per_channel_dim
    -       
    - Section Dropout: Report     dropout (  )
    """

    def __init__(
        self,
        # EEG Encoder
        eeg_emb_dim: int = 200,
        eeg_num_patches: int = 6,
        eeg_patch_size: int = 200,
        eeg_n_layer: int = 12,
        eeg_trainable: bool = True,
        # Text Encoder
        text_model_name: str = "medicalai/ClinicalBERT",
        text_trainable: bool = False,
        # Channel-Aware
        per_channel_dim: int = 32,
        text_chunk_size: int = 512,
        # Training
        lr: float = 1e-4,
        lr_eeg_frac: float = 0.5,
        weight_decay: float = 1e-4,
        temperature: float = 0.1,
        section_drop_prob: float = 0.0,
        channel_loss_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.lr_eeg = lr * lr_eeg_frac
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.per_channel_dim = per_channel_dim
        self.section_drop_prob = section_drop_prob
        self.channel_loss_weight = channel_loss_weight

        # EEG Branch
        self.eeg_branch = EEGBranchChannelAware(
            d_model=eeg_emb_dim,
            per_channel_dim=per_channel_dim,
            num_patches=eeg_num_patches,
            patch_size=eeg_patch_size,
            n_layer=eeg_n_layer,
            trainable=eeg_trainable,
        )

        # Text Branch (Separate Encoding)
        self.text_branch = TextBranchChannelAwareSeparate(
            text_dim=768,
            per_channel_dim=per_channel_dim,
            model_name=text_model_name,
            trainable=text_trainable,
            chunk_size=text_chunk_size,
            section_drop_prob=section_drop_prob,
        )

    def clear_text_cache(self):
        """Clear the text embedding cache."""
        self.text_branch.clear_cache()

    def clear_report_cache(self):
        """Clear only report cache (keep channel cache)."""
        self.text_branch.clear_report_cache()

    def get_text_cache_size(self) -> Tuple[int, int]:
        """Get the number of cached embeddings (report, channel)."""
        return len(self.text_branch._report_cache), len(self.text_branch._channel_cache)

    def get_ensemble_prototype(
        self,
        reports: List[str],
        channel_infos: List[str],
    ) -> torch.Tensor:
        """
        Generate ensemble prototype by averaging report embeddings first,
        then fusing with channel info.

        Args:
            reports: List of N report strings (synthetic reports for one class)
            channel_infos: List of C channel info strings

        Returns:
            Prototype tensor of shape (C×per_channel_dim,)
        """
        return self.text_branch.get_ensemble_prototype(reports, channel_infos)

    def forward(
        self,
        eeg_batch: torch.Tensor,
        reports: List[str],
        channel_infos: List[List[str]],
        channel_names: List[List[str]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with separate report and channel info encoding.

        Args:
            eeg_batch: (B, C, P, patch_size) - all samples have same channels
            reports: List of B report strings
            channel_infos: List of B samples, each with C channel info strings
            channel_names: List of B samples, each with C channel names

        Returns:
            eeg_emb: (B, C×per_channel_dim)
            text_emb: (B, C×per_channel_dim)
        """
        eeg_emb = self.eeg_branch(eeg_batch, channel_names)
        text_emb = self.text_branch(reports, channel_infos)

        return eeg_emb, text_emb

    @staticmethod
    def get_duplicate_report_mask(reports: List[str]) -> torch.Tensor:
        """
        Create a mask for duplicate reports in a batch.

        Args:
            reports: List of B report strings

        Returns:
            mask: (B, B) boolean tensor where mask[i,j]=True if reports are same and i!=j
        """
        B = len(reports)
        mask = torch.zeros(B, B, dtype=torch.bool)

        # Compare all pairs
        for i in range(B):
            for j in range(B):
                if i != j and reports[i] == reports[j]:
                    mask[i, j] = True

        return mask

    def multi_positive_contrastive_loss(
        self,
        logits: torch.Tensor,
        duplicate_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Contrastive loss with multiple positives per sample.
        """
        B = logits.shape[0]
        device = logits.device

        positive_mask = torch.eye(B, device=device, dtype=torch.bool)
        if duplicate_mask is not None:
            positive_mask = positive_mask | duplicate_mask.to(device)

        log_probs = F.log_softmax(logits, dim=1)

        losses = []
        for i in range(B):
            pos_mask_i = positive_mask[i]
            num_positives = pos_mask_i.sum().float()

            if num_positives > 0:
                loss_i = -log_probs[i][pos_mask_i].mean()
                losses.append(loss_i)

        if len(losses) > 0:
            loss = torch.stack(losses).mean()
        else:
            loss = torch.tensor(0.0, device=device)

        return loss

    def contrastive_loss(
        self,
        eeg_emb: torch.Tensor,
        text_emb: torch.Tensor,
        duplicate_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Symmetric contrastive loss (InfoNCE) with duplicate report masking.
        """
        logits = (eeg_emb @ text_emb.T) / self.temperature
        B = eeg_emb.shape[0]

        if duplicate_mask is not None and duplicate_mask.any():
            loss_eeg = self.multi_positive_contrastive_loss(logits, duplicate_mask)
            loss_text = self.multi_positive_contrastive_loss(logits.T, duplicate_mask)
        else:
            targets = torch.arange(B).to(logits.device)
            loss_eeg = F.cross_entropy(logits, targets)
            loss_text = F.cross_entropy(logits.T, targets)

        return (loss_eeg + loss_text) / 2

    def training_step(self, batch, batch_idx):
        eeg_batch, reports, channel_infos, channel_names, sample_ids = batch
        batch_size = eeg_batch.shape[0]
        num_channels = eeg_batch.shape[1]

        eeg_emb, text_emb = self(eeg_batch, reports, channel_infos, channel_names)

        # Get duplicate report mask
        duplicate_mask = self.get_duplicate_report_mask(reports)
        loss = self.contrastive_loss(eeg_emb, text_emb, duplicate_mask)

        # Logging
        self.log("train/loss", loss, prog_bar=True, batch_size=batch_size)

        num_duplicates = duplicate_mask.sum().item() // 2
        self.log("train/num_duplicate_pairs", float(num_duplicates), batch_size=batch_size)
        self.log("train/num_channels", float(num_channels), batch_size=batch_size)

        # Log embedding statistics (less frequently)
        if batch_idx % 100 == 0:
            self.log("train/eeg_norm", eeg_emb.norm(dim=-1).mean(), batch_size=batch_size)
            self.log("train/text_norm", text_emb.norm(dim=-1).mean(), batch_size=batch_size)
            if self.text_branch._cache_enabled:
                report_cache_size, channel_cache_size = self.get_text_cache_size()
                self.log("train/report_cache_size", float(report_cache_size), batch_size=batch_size)
                self.log("train/channel_cache_size", float(channel_cache_size), batch_size=batch_size)

        return loss

    def validation_step(self, batch, batch_idx):
        eeg_batch, reports, channel_infos, channel_names, sample_ids = batch
        batch_size = eeg_batch.shape[0]

        eeg_emb, text_emb = self(eeg_batch, reports, channel_infos, channel_names)

        duplicate_mask = self.get_duplicate_report_mask(reports)
        loss = self.contrastive_loss(eeg_emb, text_emb, duplicate_mask)

        self.log("val/loss", loss, prog_bar=True, batch_size=batch_size)

        return loss

    def configure_optimizers(self):
        # Separate learning rates
        eeg_params = list(self.eeg_branch.parameters())
        fusion_params = list(self.text_branch.fusion_fc.parameters())

        # Text encoder is usually frozen, but include if trainable
        if self.text_branch._text_trainable:
            text_encoder_params = list(self.text_branch.text_encoder.parameters())
        else:
            text_encoder_params = []

        param_groups = [
            {'params': eeg_params, 'lr': self.lr_eeg},
            {'params': fusion_params, 'lr': self.lr},
        ]

        if text_encoder_params:
            param_groups.append({
                'params': text_encoder_params,
                'lr': self.lr * 0.01
            })

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/loss',
                'interval': 'epoch',
                'frequency': 1,
            }
        }


def extract_labels_from_reports(reports: List[str]) -> torch.Tensor:
    """
    Extract labels from report strings (for Separate encoding model).

    Args:
        reports: List of B report strings

    Returns:
        labels: (B, 4) tensor [pathological, gender, under_50, medication]
    """
    labels_pathological = []
    labels_gender = []
    labels_under_50 = []
    labels_medication = []

    for text in reports:
        # Pathological
        match = re.search(r"pathological: (\w+)", text)
        if match:
            labels_pathological.append(1 if match.group(1).lower() == 'true' else 0)
        else:
            labels_pathological.append(0)

        # Gender
        match = re.search(r"gender: (\w+)", text)
        if match:
            labels_gender.append(1 if match.group(1).lower() == 'f' else 0)
        else:
            labels_gender.append(0)

        # Age
        match = re.search(r"age: (\d+)", text)
        if match:
            age = int(match.group(1))
            labels_under_50.append(1 if age < 50 else 0)
        else:
            labels_under_50.append(0)

        # Medication
        match = re.search(r"MEDICATIONS:\s*(.*?)(?:,\s+[A-Z][A-Z\s]*:|$)", text, re.IGNORECASE)
        if match:
            med_text = match.group(1).strip().lower()
            has_med = len(med_text) > 0 and med_text not in ['none', '.', ',', '']
            labels_medication.append(1 if has_med else 0)
        else:
            labels_medication.append(0)

    return torch.stack([
        torch.LongTensor(labels_pathological),
        torch.LongTensor(labels_gender),
        torch.LongTensor(labels_under_50),
        torch.LongTensor(labels_medication),
    ], dim=1)


def extract_labels_from_channel_texts(channel_texts: List[List[str]]) -> torch.Tensor:
    """
    Extract labels from channel texts (uses first channel's text for each sample).

    Args:
        channel_texts: List of B samples, each with C texts

    Returns:
        labels: (B, 4) tensor [pathological, gender, under_50, medication]
    """
    # Use first channel's text (all channels have same report)
    texts = [sample[0] for sample in channel_texts]

    labels_pathological = []
    labels_gender = []
    labels_under_50 = []
    labels_medication = []

    for text in texts:
        # Pathological
        match = re.search(r"pathological: (\w+)", text)
        if match:
            labels_pathological.append(1 if match.group(1).lower() == 'true' else 0)
        else:
            labels_pathological.append(0)

        # Gender
        match = re.search(r"gender: (\w+)", text)
        if match:
            labels_gender.append(1 if match.group(1).lower() == 'f' else 0)
        else:
            labels_gender.append(0)

        # Age
        match = re.search(r"age: (\d+)", text)
        if match:
            age = int(match.group(1))
            labels_under_50.append(1 if age < 50 else 0)
        else:
            labels_under_50.append(0)

        # Medication
        match = re.search(r"MEDICATIONS:\s*(.*?)(?:,\s+[A-Z][A-Z\s]*:|$)", text, re.IGNORECASE)
        if match:
            med_text = match.group(1).strip().lower()
            has_med = len(med_text) > 0 and med_text not in ['none', '.', ',', '']
            labels_medication.append(1 if has_med else 0)
        else:
            labels_medication.append(0)

    return torch.stack([
        torch.LongTensor(labels_pathological),
        torch.LongTensor(labels_gender),
        torch.LongTensor(labels_under_50),
        torch.LongTensor(labels_medication),
    ], dim=1)


class CBraModCLIPChannelAwareSeparateV2G(pl.LightningModule):
    """
    Channel-Aware CBraMod-CLIP Model with Separate Encoding and Global Embedding (V2G).

    V2G :
    - V2 Dual Contrastive Loss 
    -   + Global Embedding 
    - EEG Global: d_model(200d) Attention Pooling →    
    - Text Global: Report-only projection →  / 
    -  : (B, global_dim + C×per_channel_dim) - Global  
    """

    def __init__(
        self,
        # EEG Encoder
        eeg_emb_dim: int = 200,
        eeg_num_patches: int = 6,
        eeg_patch_size: int = 200,
        eeg_n_layer: int = 12,
        eeg_trainable: bool = True,
        # Text Encoder
        text_model_name: str = "medicalai/ClinicalBERT",
        text_trainable: bool = False,
        # Channel-Aware
        per_channel_dim: int = 32,
        global_dim: int = 64,  # V2G: Global embedding dimension
        text_chunk_size: int = 512,
        # Training
        lr: float = 1e-4,
        lr_eeg_frac: float = 0.5,
        weight_decay: float = 1e-4,
        temperature: float = 0.1,
        section_drop_prob: float = 0.0,
        # Channel-level contrastive loss weight
        channel_loss_weight: float = 0.5,
        # Number of channels to sample per sample for channel loss
        num_sampled_channels: int = 3,
        # DCL (Decoupled Contrastive Learning) loss
        use_dcl_loss: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.lr_eeg = lr * lr_eeg_frac
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.per_channel_dim = per_channel_dim
        self.global_dim = global_dim
        self.section_drop_prob = section_drop_prob
        self.channel_loss_weight = channel_loss_weight
        self.num_sampled_channels = num_sampled_channels
        self.use_dcl_loss = use_dcl_loss

        # EEG Branch with Global Embedding
        self.eeg_branch = EEGBranchChannelAwareWithGlobal(
            d_model=eeg_emb_dim,
            per_channel_dim=per_channel_dim,
            global_dim=global_dim,
            num_patches=eeg_num_patches,
            patch_size=eeg_patch_size,
            n_layer=eeg_n_layer,
            trainable=eeg_trainable,
        )

        # Text Branch with Global Embedding (Separate Encoding)
        self.text_branch = TextBranchChannelAwareSeparateWithGlobal(
            text_dim=768,
            per_channel_dim=per_channel_dim,
            global_dim=global_dim,
            model_name=text_model_name,
            trainable=text_trainable,
            chunk_size=text_chunk_size,
            section_drop_prob=section_drop_prob,
        )

    def clear_text_cache(self):
        """Clear the text embedding cache."""
        self.text_branch.clear_cache()

    def clear_report_cache(self):
        """Clear only report cache (keep channel cache)."""
        self.text_branch.clear_report_cache()

    def get_text_cache_size(self) -> Tuple[int, int]:
        """Get the number of cached embeddings (report, channel)."""
        return len(self.text_branch._report_cache), len(self.text_branch._channel_cache)

    def get_ensemble_prototype(
        self,
        reports: List[str],
        channel_infos: List[str],
    ) -> torch.Tensor:
        """Generate ensemble prototype."""
        return self.text_branch.get_ensemble_prototype(reports, channel_infos)

    def forward(
        self,
        eeg_batch: torch.Tensor,
        reports: List[str],
        channel_infos: List[List[str]],
        channel_names: List[List[str]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with separate report and channel info encoding.

        Args:
            eeg_batch: (B, C, P, patch_size)
            reports: List of B report strings
            channel_infos: List of B samples, each with C channel info strings
            channel_names: List of B samples, each with C channel names

        Returns:
            eeg_emb_full: (B, global_dim + C×per_channel_dim) -   (L2 norm)
            text_emb_full: (B, global_dim + C×per_channel_dim) -   (L2 norm)
            eeg_emb_channels: (B, C, per_channel_dim) -   (Global ,  L2 norm)
            text_emb_channels: (B, C, per_channel_dim) -   (Global ,  L2 norm)
        """
        # EEG branch
        eeg_emb_full, eeg_emb_channels = self.eeg_branch(
            eeg_batch, channel_names, return_channel_embs=True
        )

        # Text branch
        text_emb_full, text_emb_channels = self.text_branch(
            reports, channel_infos, return_channel_embs=True
        )

        return eeg_emb_full, text_emb_full, eeg_emb_channels, text_emb_channels

    @staticmethod
    def get_duplicate_report_mask(reports: List[str]) -> torch.Tensor:
        """
        Create a mask for duplicate reports in a batch.

        Returns:
            mask: (B, B) boolean tensor where mask[i,j]=True if reports are same and i!=j
        """
        B = len(reports)
        mask = torch.zeros(B, B, dtype=torch.bool)

        for i in range(B):
            for j in range(B):
                if i != j and reports[i] == reports[j]:
                    mask[i, j] = True

        return mask

    def multi_positive_contrastive_loss(
        self,
        logits: torch.Tensor,
        positive_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Contrastive loss with multiple positives per sample.
        """
        N = logits.shape[0]
        device = logits.device

        log_probs = F.log_softmax(logits, dim=1)

        losses = []
        for i in range(N):
            pos_mask_i = positive_mask[i]
            num_positives = pos_mask_i.sum().float()

            if num_positives > 0:
                loss_i = -log_probs[i][pos_mask_i].mean()
                losses.append(loss_i)

        if len(losses) > 0:
            loss = torch.stack(losses).mean()
        else:
            loss = torch.tensor(0.0, device=device)

        return loss

    def dcl_contrastive_loss(
        self,
        logits: torch.Tensor,
        positive_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        DCL (Decoupled Contrastive Learning) style contrastive loss.
        """
        N = logits.shape[0]
        device = logits.device
        negative_mask = ~positive_mask

        losses = []
        for i in range(N):
            pos_mask_i = positive_mask[i]
            neg_mask_i = negative_mask[i]

            num_positives = pos_mask_i.sum()
            num_negatives = neg_mask_i.sum()

            if num_positives > 0 and num_negatives > 0:
                pos_logits = logits[i][pos_mask_i]
                neg_logits = logits[i][neg_mask_i]

                neg_max = neg_logits.max()
                neg_log_sum_exp = neg_max + torch.log(torch.exp(neg_logits - neg_max).sum())

                loss_i = (-pos_logits + neg_log_sum_exp).mean()
                losses.append(loss_i)

        if len(losses) > 0:
            return torch.stack(losses).mean()
        else:
            return torch.tensor(0.0, device=device)

    def report_contrastive_loss(
        self,
        eeg_emb: torch.Tensor,
        text_emb: torch.Tensor,
        duplicate_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Loss 1:    ( , Global )
        """
        logits = (eeg_emb @ text_emb.T) / self.temperature
        B = eeg_emb.shape[0]
        device = logits.device

        positive_mask = torch.eye(B, device=device, dtype=torch.bool)
        if duplicate_mask is not None:
            positive_mask = positive_mask | duplicate_mask.to(device)

        if self.use_dcl_loss:
            loss_eeg = self.dcl_contrastive_loss(logits, positive_mask)
            loss_text = self.dcl_contrastive_loss(logits.T, positive_mask)
        else:
            if positive_mask.sum() > B:
                loss_eeg = self.multi_positive_contrastive_loss(logits, positive_mask)
                loss_text = self.multi_positive_contrastive_loss(logits.T, positive_mask)
            else:
                targets = torch.arange(B, device=device)
                loss_eeg = F.cross_entropy(logits, targets)
                loss_text = F.cross_entropy(logits.T, targets)

        return (loss_eeg + loss_text) / 2

    def channel_contrastive_loss(
        self,
        eeg_channels: torch.Tensor,
        text_channels: torch.Tensor,
        duplicate_mask: torch.Tensor,
        num_sampled_channels: int = 3,
    ) -> torch.Tensor:
        """
        Loss 2:    (  , Global )
        """
        B, C, D = eeg_channels.shape
        device = eeg_channels.device
        K = min(num_sampled_channels, C)

        sampled_indices = torch.stack([
            torch.randperm(C, device=device)[:K] for _ in range(B)
        ])

        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, K)
        eeg_sampled = eeg_channels[batch_idx, sampled_indices]
        text_sampled = text_channels[batch_idx, sampled_indices]

        eeg_flat = eeg_sampled.view(B * K, D)
        text_flat = text_sampled.view(B * K, D)

        logits = (eeg_flat @ text_flat.T) / self.temperature

        positive_mask = torch.zeros(B * K, B * K, dtype=torch.bool, device=device)
        positive_mask.fill_diagonal_(True)

        for i in range(B):
            for j in range(B):
                if i != j and duplicate_mask[i, j]:
                    for ki in range(K):
                        for kj in range(K):
                            if sampled_indices[i, ki] == sampled_indices[j, kj]:
                                idx_i = i * K + ki
                                idx_j = j * K + kj
                                positive_mask[idx_i, idx_j] = True

        if self.use_dcl_loss:
            loss_eeg = self.dcl_contrastive_loss(logits, positive_mask)
            loss_text = self.dcl_contrastive_loss(logits.T, positive_mask)
        else:
            loss_eeg = self.multi_positive_contrastive_loss(logits, positive_mask)
            loss_text = self.multi_positive_contrastive_loss(logits.T, positive_mask)

        return (loss_eeg + loss_text) / 2

    def training_step(self, batch, batch_idx):
        eeg_batch, reports, channel_infos, channel_names, sample_ids = batch

        eeg_emb_full, text_emb_full, eeg_channels, text_channels = self(
            eeg_batch, reports, channel_infos, channel_names
        )

        duplicate_mask = self.get_duplicate_report_mask(reports)

        loss1 = self.report_contrastive_loss(eeg_emb_full, text_emb_full, duplicate_mask)
        loss2 = self.channel_contrastive_loss(
            eeg_channels, text_channels, duplicate_mask, self.num_sampled_channels
        )

        total_loss = loss1 + self.channel_loss_weight * loss2

        with torch.no_grad():
            logits = eeg_emb_full @ text_emb_full.T
            preds = logits.argmax(dim=1)
            targets = torch.arange(len(preds), device=preds.device)
            acc = (preds == targets).float().mean()

        batch_size = eeg_batch.shape[0]
        self.log("train/loss", total_loss, batch_size=batch_size, prog_bar=True)
        self.log("train/loss_report", loss1, batch_size=batch_size)
        self.log("train/loss_channel", loss2, batch_size=batch_size)
        self.log("train/acc", acc, batch_size=batch_size)

        num_duplicates = duplicate_mask.sum().item() // 2
        self.log("train/num_duplicate_pairs", float(num_duplicates), batch_size=batch_size)

        return total_loss

    def validation_step(self, batch, batch_idx):
        eeg_batch, reports, channel_infos, channel_names, sample_ids = batch

        eeg_emb_full, text_emb_full, eeg_channels, text_channels = self(
            eeg_batch, reports, channel_infos, channel_names
        )

        duplicate_mask = self.get_duplicate_report_mask(reports)

        loss1 = self.report_contrastive_loss(eeg_emb_full, text_emb_full, duplicate_mask)
        loss2 = self.channel_contrastive_loss(
            eeg_channels, text_channels, duplicate_mask, self.num_sampled_channels
        )

        total_loss = loss1 + self.channel_loss_weight * loss2

        batch_size = eeg_batch.shape[0]
        self.log("val/loss", total_loss, batch_size=batch_size, prog_bar=True, sync_dist=True)
        self.log("val/loss_report", loss1, batch_size=batch_size)
        self.log("val/loss_channel", loss2, batch_size=batch_size)

        return total_loss

    def configure_optimizers(self):
        eeg_params = list(self.eeg_branch.parameters())
        fusion_params = list(self.text_branch.fusion_fc.parameters())
        global_proj_params = list(self.text_branch.report_global_proj.parameters())

        if self.text_branch._text_trainable:
            text_encoder_params = list(self.text_branch.text_encoder.parameters())
        else:
            text_encoder_params = []

        param_groups = [
            {'params': eeg_params, 'lr': self.lr_eeg},
            {'params': fusion_params, 'lr': self.lr},
            {'params': global_proj_params, 'lr': self.lr},
        ]

        if text_encoder_params:
            param_groups.append({
                'params': text_encoder_params,
                'lr': self.lr * 0.01
            })

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/loss',
                'interval': 'epoch',
                'frequency': 1,
            }
        }

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, **kwargs):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        hparams = checkpoint.get('hyper_parameters', {})
        hparams.update(kwargs)

        model = cls(**hparams)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        return model


if __name__ == '__main__':
    print("Testing Channel-Aware CLIP Model...")

    # TUAB channel names
    channel_names = [
        "EEG A1-REF", "EEG A2-REF", "EEG FP1-REF", "EEG FP2-REF",
        "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
        "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
        "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF",
        "EEG T5-REF", "EEG T6-REF", "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF"
    ]

    # Test configuration
    batch_size = 2
    num_channels = len(channel_names)
    num_patches = 6
    patch_size = 200
    per_channel_dim = 32

    print(f"\nConfiguration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Num channels: {num_channels}")
    print(f"  Num patches: {num_patches}")
    print(f"  Per-channel dim: {per_channel_dim}")
    print(f"  Expected embedding dim: {num_channels * per_channel_dim}")

    # Create dummy data
    eeg_batch = torch.randn(batch_size, num_channels, num_patches, patch_size)

    # Create dummy channel texts
    report = "age: 39, gender: M, pathological: True, MEDICATIONS: none"
    channel_texts = []
    for b in range(batch_size):
        sample_texts = []
        for ch in channel_names:
            ch_short = ch.replace("EEG ", "").replace("-REF", "")
            text = f"10-20 system... Channel: {ch_short}. {report}"
            sample_texts.append(text)
        channel_texts.append(sample_texts)

    # Test EEG Branch only (no GPU needed)
    print("\n=== Testing EEG Branch ===")
    eeg_branch = EEGBranchChannelAware(
        d_model=200,
        per_channel_dim=per_channel_dim,
        num_patches=num_patches,
        patch_size=patch_size,
        n_layer=2,  # Smaller for testing
        trainable=True,
    )

    with torch.no_grad():
        eeg_emb = eeg_branch(eeg_batch, channel_names)

    print(f"EEG embedding shape: {eeg_emb.shape}")  # Should be (2, 672)
    print(f"EEG embedding norm: {eeg_emb.norm(dim=-1)}")  # Should be ~1.0

    print("\n✅ EEG Branch test passed!")
    print(f"   Output dimension: {eeg_emb.shape[1]} (expected: {num_channels * per_channel_dim})")
