# Channel Name Encoding Module

import re
import torch
import torch.nn as nn
from typing import List, Dict, Tuple


# 10-20 System Region mapping (7 regions)
REGION_MAP = {
    'FP': 0,  # Frontal Pole
    'F': 1,   # Frontal
    'C': 2,   # Central
    'T': 3,   # Temporal
    'P': 4,   # Parietal
    'O': 5,   # Occipital
    'A': 6,   # Auricular (ear reference)
}

# Hemisphere mapping
HEMISPHERE_MAP = {
    'left': 0,    # Odd numbers (1, 3, 5, 7)
    'right': 1,   # Even numbers (2, 4, 6, 8)
    'midline': 2, # Z (zero)
}

# Reference type mapping
TYPE_MAP = {
    'REF': 0,  # Reference montage
    'LE': 1,   # Linked ears or other
}


def parse_single_electrode(name: str) -> Dict:
    """
    Parse a single electrode name (e.g., "FP1", "F7", "CZ").

    Args:
        name: Single electrode name like "FP1", "F7", "CZ", "O2"

    Returns:
        Dictionary with region, hemisphere, number info
    """
    clean_name = name.upper().strip()

    # Parse region (letters at the beginning)
    letter_match = re.match(r'^([A-Z]+)', clean_name)
    if letter_match:
        position_str = letter_match.group(1)
    else:
        raise ValueError(f"Cannot parse position from electrode: {name}")

    # Map position string to standard region (10-20 only)
    if position_str.startswith('FP'):
        region = 'FP'
    elif position_str.startswith('F'):
        region = 'F'
    elif position_str.startswith('C'):
        region = 'C'
    elif position_str.startswith('T'):
        region = 'T'
    elif position_str.startswith('P'):
        region = 'P'
    elif position_str.startswith('O'):
        region = 'O'
    elif position_str.startswith('A'):
        region = 'A'
    else:
        raise ValueError(f"Unknown region: {position_str} from electrode {name}")

    # Parse number/hemisphere
    number_match = re.search(r'(\d+|Z)$', clean_name)
    if number_match:
        num_str = number_match.group(1)
        if num_str == 'Z':
            hemisphere = 'midline'
            number = 0
        else:
            number = int(num_str)
            if number % 2 == 1:  # Odd = left
                hemisphere = 'left'
            else:  # Even = right
                hemisphere = 'right'
    else:
        # No number (shouldn't happen in standard 10-20)
        hemisphere = 'midline'
        number = 0

    return {
        'region': region,
        'region_idx': REGION_MAP[region],
        'hemisphere': hemisphere,
        'hemisphere_idx': HEMISPHERE_MAP[hemisphere],
        'number': number,
    }


def parse_channel_name(name: str) -> Dict:
    """
    Parse a 10-20 system channel name into its components.
    Supports both standard montage (e.g., "EEG FP1-REF") and
    bipolar montage (e.g., "FP1-F7").

    Args:
        name: Channel name like "EEG FP1-REF", "FP1", "CZ", "FP1-F7", etc.

    Returns:
        Dictionary with:
            - region: str (FP, F, C, T, P, O, A)
            - region_idx: int (0-6)
            - hemisphere: str (left, right, midline)
            - hemisphere_idx: int (0-2)
            - number: int (electrode number, 0 for midline)
            - type: str (REF, LE)
            - type_idx: int (0-1)

    Examples:
        "EEG FP1-REF" → region='FP', hemisphere='left', number=1, type='REF'
        "EEG C4-REF" → region='C', hemisphere='right', number=4, type='REF'
        "FP1-F7" → region='FP', hemisphere='left', number=4.0 (bipolar average)
    """
    # Clean the name
    clean_name = name.replace("EEG ", "").strip()

    # Check for bipolar montage: has '-' but not '-REF' or '-LE'
    if '-' in clean_name:
        upper_name = clean_name.upper()
        # Check if it's a reference suffix
        if upper_name.endswith('-REF'):
            # Standard montage with REF suffix
            ref_type = 'REF'
            electrode_name = clean_name[:-4]  # Remove '-REF'
            parsed = parse_single_electrode(electrode_name)
            return {
                **parsed,
                'type': ref_type,
                'type_idx': TYPE_MAP[ref_type],
            }
        elif upper_name.endswith('-LE'):
            # Standard montage with LE suffix
            ref_type = 'LE'
            electrode_name = clean_name[:-3]  # Remove '-LE'
            parsed = parse_single_electrode(electrode_name)
            return {
                **parsed,
                'type': ref_type,
                'type_idx': TYPE_MAP[ref_type],
            }
        else:
            # Bipolar montage (e.g., "FP1-F7")
            parts = clean_name.split('-')
            if len(parts) == 2:
                e1 = parse_single_electrode(parts[0])
                e2 = parse_single_electrode(parts[1])

                # Combine hemisphere: if different hemispheres, use midline
                if e1['hemisphere'] == e2['hemisphere']:
                    hemisphere = e1['hemisphere']
                else:
                    hemisphere = 'midline'  # Cross-hemisphere bipolar

                # Number: average of the two electrodes
                avg_number = (e1['number'] + e2['number']) / 2

                return {
                    'region': e1['region'],  # Use first electrode's region name
                    'region_idx': e1['region_idx'],
                    'region_idx_2': e2['region_idx'],
                    'is_bipolar': True,
                    'hemisphere': hemisphere,
                    'hemisphere_idx': HEMISPHERE_MAP[hemisphere],
                    'number': avg_number,
                    'type': 'REF',  # Default for bipolar
                    'type_idx': TYPE_MAP['REF'],
                }
            else:
                raise ValueError(f"Cannot parse bipolar channel: {name}")

    # No hyphen: single electrode without reference suffix
    parsed = parse_single_electrode(clean_name)
    return {
        **parsed,
        'type': 'REF',
        'type_idx': TYPE_MAP['REF'],
    }


def parse_channel_names_batch(names: List[str]) -> Dict[str, torch.Tensor]:
    """
    Parse a batch of channel names into tensors.

    Args:
        names: List of channel names

    Returns:
        Dictionary with tensors:
            - region_idx: (C,) LongTensor (first electrode for bipolar)
            - region_idx_2: (C,) LongTensor (second electrode for bipolar, same as first for non-bipolar)
            - is_bipolar: (C,) BoolTensor
            - hemisphere_idx: (C,) LongTensor
            - number: (C,) FloatTensor
            - type_idx: (C,) LongTensor
    """
    parsed = [parse_channel_name(name) for name in names]

    return {
        'region_idx': torch.LongTensor([p['region_idx'] for p in parsed]),
        'region_idx_2': torch.LongTensor([p.get('region_idx_2', p['region_idx']) for p in parsed]),
        'is_bipolar': torch.BoolTensor([p.get('is_bipolar', False) for p in parsed]),
        'hemisphere_idx': torch.LongTensor([p['hemisphere_idx'] for p in parsed]),
        'number': torch.FloatTensor([p['number'] for p in parsed]),
        'type_idx': torch.LongTensor([p['type_idx'] for p in parsed]),
    }


class ChannelNameEmbedding(nn.Module):
    """
    Learnable embedding layer for 10-20 system channel names.

    Converts channel names to dense embeddings that encode:
    - Region (FP, F, C, T, P, O, A) - 7 regions
    - Hemisphere (left, right, midline) - 3 types
    - Number (1-8, 0 for midline) - continuous value
    - Reference type (REF, LE) - 2 types

    This replaces positional encoding and provides channel-order independence.
    """

    def __init__(
        self,
        output_dim: int = 200,
        region_dim: int = 32,
        hemisphere_dim: int = 16,
        number_dim: int = 16,
        type_dim: int = 8,
    ):
        """
        Args:
            output_dim: Output dimension (should match d_model of transformer)
            region_dim: Dimension for region embedding (7 regions)
            hemisphere_dim: Dimension for hemisphere embedding (3 types)
            number_dim: Dimension for number embedding (continuous)
            type_dim: Dimension for reference type embedding (2 types)
        """
        super().__init__()

        self.output_dim = output_dim
        self.intermediate_dim = region_dim + hemisphere_dim + number_dim + type_dim

        # Region embedding: 7 regions (FP, F, C, T, P, O, A)
        self.region_emb = nn.Embedding(7, region_dim)

        # Hemisphere embedding: 3 types (left, right, midline)
        self.hemisphere_emb = nn.Embedding(3, hemisphere_dim)

        # Number embedding: continuous value (0-10) → number_dim
        self.number_proj = nn.Sequential(
            nn.Linear(1, number_dim),
            nn.GELU(),
        )

        # Reference type embedding: 2 types (REF, LE)
        self.type_emb = nn.Embedding(2, type_dim)

        # Expand to output dimension
        self.expand = nn.Sequential(
            nn.Linear(self.intermediate_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

        # Initialize embeddings
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights."""
        nn.init.normal_(self.region_emb.weight, std=0.02)
        nn.init.normal_(self.hemisphere_emb.weight, std=0.02)
        nn.init.normal_(self.type_emb.weight, std=0.02)

    def forward(self, channel_names: List[str]) -> torch.Tensor:
        """
        Generate embeddings for channel names.

        Args:
            channel_names: List of C channel names

        Returns:
            Tensor of shape (C, output_dim)
        """
        # Parse channel names
        parsed = parse_channel_names_batch(channel_names)

        # Move tensors to same device as embeddings
        device = self.region_emb.weight.device
        region_idx = parsed['region_idx'].to(device)
        region_idx_2 = parsed['region_idx_2'].to(device)
        is_bipolar = parsed['is_bipolar'].to(device)
        hemisphere_idx = parsed['hemisphere_idx'].to(device)
        number = parsed['number'].to(device)
        type_idx = parsed['type_idx'].to(device)

        region_emb_1 = self.region_emb(region_idx)  # (C, region_dim)
        region_emb_2 = self.region_emb(region_idx_2)  # (C, region_dim)
        region_emb = torch.where(
            is_bipolar.unsqueeze(-1),
            (region_emb_1 + region_emb_2) / 2,
            region_emb_1
        )

        hemisphere_emb = self.hemisphere_emb(hemisphere_idx)  # (C, hemisphere_dim)
        number_emb = self.number_proj(number.unsqueeze(-1))  # (C, number_dim)

        type_emb_lookup = self.type_emb(type_idx)  # (C, type_dim)
        type_emb = torch.where(
            is_bipolar.unsqueeze(-1),
            torch.zeros_like(type_emb_lookup),
            type_emb_lookup
        )

        # Concatenate all embeddings
        combined = torch.cat([region_emb, hemisphere_emb, number_emb, type_emb], dim=-1)  # (C, intermediate_dim)

        # Expand to output dimension
        output = self.expand(combined)  # (C, output_dim)

        return output

    def forward_with_cache(
        self,
        channel_names: List[str],
        cache: Dict[str, torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Generate embeddings with optional caching for efficiency.

        Args:
            channel_names: List of C channel names
            cache: Optional cache dictionary from previous call

        Returns:
            Tuple of (embeddings, cache)
        """
        # Create cache key
        cache_key = tuple(channel_names)

        if cache is not None and cache_key in cache:
            return cache[cache_key], cache

        embeddings = self.forward(channel_names)

        if cache is None:
            cache = {}
        cache[cache_key] = embeddings

        return embeddings, cache


if __name__ == '__main__':
    # Test the module
    print("Testing Channel Name Encoding (10-20 System)...")

    # Test 10-20 standard montage parsing
    test_names = [
        "EEG FP1-REF", "EEG FP2-REF", "EEG FPZ-REF",
        "EEG F3-REF", "EEG F4-REF", "EEG F7-REF", "EEG F8-REF", "EEG FZ-REF",
        "EEG C3-REF", "EEG C4-REF", "EEG CZ-REF",
        "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF",
        "EEG P3-REF", "EEG P4-REF", "EEG PZ-REF",
        "EEG O1-REF", "EEG O2-REF", "EEG OZ-REF",
        "EEG A1-REF", "EEG A2-REF",
    ]

    print("\n=== Standard Montage Parsing Test ===")
    for name in test_names[:8]:
        parsed = parse_channel_name(name)
        print(f"{name}: region={parsed['region']}, hemisphere={parsed['hemisphere']}, "
              f"number={parsed['number']}, type={parsed['type']}")

    # Test bipolar montage parsing
    bipolar_names = [
        "FP1-F7", "F7-T3", "T3-T5", "T5-O1",    # Left temporal chain
        "FP2-F8", "F8-T4", "T4-T6", "T6-O2",    # Right temporal chain
        "FP1-F3", "F3-C3", "C3-P3", "P3-O1",    # Left parasagittal chain
        "FP2-F4", "F4-C4", "C4-P4", "P4-O2",    # Right parasagittal chain
    ]

    print("\n=== Bipolar Montage Parsing Test ===")
    for name in bipolar_names:
        parsed = parse_channel_name(name)
        print(f"{name}: region={parsed['region']}, hemisphere={parsed['hemisphere']}, "
              f"number={parsed['number']:.1f}, region_idx={parsed['region_idx']}, "
              f"region_idx_2={parsed.get('region_idx_2', 'N/A')}, is_bipolar={parsed.get('is_bipolar', False)}")

    print("\n=== Embedding Test (Standard) ===")
    model = ChannelNameEmbedding(output_dim=200)
    embeddings = model(test_names)
    print(f"Input: {len(test_names)} channel names")
    print(f"Output shape: {embeddings.shape}")  # Should be (23, 200)
    print(f"Output device: {embeddings.device}")

    # Test that previously colliding channels now have different embeddings
    print("\n=== Collision Resolution Test ===")
    cos_sim = torch.nn.functional.cosine_similarity

    collision_pairs = [
        ("F3", "F7", " :  region,  number"),
        ("T3", "T5", " :  region,  number"),
        ("F4", "F8", " :  region,  number"),
        ("T4", "T6", " :  region,  number"),
    ]

    for ch1, ch2, desc in collision_pairs:
        emb = model([ch1, ch2])
        sim = cos_sim(emb[0:1], emb[1:2]).item()
        status = "GOOD (< 1.0)" if sim < 0.999 else "BAD (= 1.0)"
        print(f"{ch1} vs {ch2}: similarity={sim:.4f} - {status} ({desc})")

    print("\n=== Bipolar Embedding Test ===")
    bipolar_embeddings = model(bipolar_names)
    print(f"Input: {len(bipolar_names)} bipolar channel names")
    print(f"Output shape: {bipolar_embeddings.shape}")  # Should be (16, 200)

    # Verify bipolar uses learned embeddings (region average + type masking)
    print("\n=== Bipolar Processing Verification ===")
    # Check that bipolar channels use averaged region embeddings
    parsed_batch = parse_channel_names_batch(bipolar_names)
    print(f"is_bipolar flags: {parsed_batch['is_bipolar'].tolist()}")
    print(f"All bipolar: {parsed_batch['is_bipolar'].all().item()}")

    # Compare with standard montage
    mixed_names = ["EEG FP1-REF", "FP1-F7"]  # one standard, one bipolar
    parsed_mixed = parse_channel_names_batch(mixed_names)
    print(f"\nMixed test: {mixed_names}")
    print(f"is_bipolar: {parsed_mixed['is_bipolar'].tolist()}")
    print(f"region_idx: {parsed_mixed['region_idx'].tolist()}")
    print(f"region_idx_2: {parsed_mixed['region_idx_2'].tolist()}")
