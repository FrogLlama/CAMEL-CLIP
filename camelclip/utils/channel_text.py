# Channel Text Generation Utilities

import os
import re
import yaml
from typing import List, Dict, Optional


def load_channel_descriptions(yaml_path: Optional[str] = None) -> Dict:
    """
    Load channel descriptions from YAML file.

    Args:
        yaml_path: Path to channel_descriptions.yaml. If None, uses default path.

    Returns:
        Dictionary containing channels and text_template_channel_only
    """
    if yaml_path is None:
        # Default path relative to project root
        from config import PROJECT_ROOT, CHANNEL_DESCRIPTIONS_PATH
        yaml_path = os.path.join(PROJECT_ROOT, CHANNEL_DESCRIPTIONS_PATH)

    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def parse_short_name(full_name: str) -> str:
    """
    Extract short channel name from full name.

    Examples:
        "EEG FP1-REF" → "FP1"
        "EEG T3-REF" → "T3"
        "FP1" → "FP1"
        "EEG CZ-REF" → "CZ"
    """
    # Remove "EEG " prefix if present
    name = full_name.replace("EEG ", "")
    # Remove "-REF" or "-LE" suffix if present
    name = re.sub(r'-REF$|-LE$', '', name)
    return name.strip().upper()


def generate_findings_summary(findings: List[Dict]) -> str:
    """
    Generate a summary string from findings list.

    Args:
        findings: List of finding dicts with 'type' and 'description' keys

    Returns:
        Semicolon-separated string of finding descriptions
    """
    if not findings:
        return ""
    return "; ".join([f.get('description', '') for f in findings])


def generate_findings_detail(findings: List[Dict]) -> str:
    """
    Generate detailed findings string with type labels.

    Args:
        findings: List of finding dicts with 'type' and 'description' keys

    Returns:
        Newline-separated string with [Type]: description format
    """
    if not findings:
        return ""
    lines = []
    for f in findings:
        f_type = f.get('type', 'Finding')
        f_desc = f.get('description', '')
        lines.append(f"[{f_type}] {f_desc}")
    return "\n".join(lines)


def get_relevant_general_findings(
    channel_name: str,
    descriptions: Optional[Dict] = None
) -> List[Dict]:
    """
    Get general findings relevant to a specific channel based on location field.

    Args:
        channel_name: Short channel name like "FP1", "O1", etc.
        descriptions: Loaded yaml dict (optional, will load if None)

    Returns:
        List of relevant general findings as dicts with 'type' and 'description'
    """
    if descriptions is None:
        descriptions = get_cached_descriptions()

    short_name = parse_short_name(channel_name)
    general_findings = descriptions.get('general_findings', {})

    relevant = []
    for finding_name, finding_info in general_findings.items():
        # Skip nested structures like benign_variants
        if not isinstance(finding_info, dict) or 'location' not in finding_info:
            continue

        location = finding_info.get('location', '')
        # Check if channel name appears in location field
        if short_name in location.upper().replace(' ', ''):
            desc = finding_info.get('description', '')
            clinical_note = finding_info.get('clinical_note', '')
            if clinical_note:
                desc = f"{desc} ({clinical_note})"
            relevant.append({
                'type': 'General',
                'description': desc
            })

    return relevant


def generate_channel_info_only(
    channel_name: str,
    descriptions: Optional[Dict] = None
) -> str:
    """
    Generate channel information text.

    Args:
        channel_name: Short channel name like "FP1", "FP2", etc.
        descriptions: Loaded yaml dict (optional, will load if None)

    Returns:
        Channel info text string with location and findings summary
    """
    if descriptions is None:
        descriptions = load_channel_descriptions()

    # Get short name (handle both "FP1" and "EEG FP1-REF" formats)
    short_name = parse_short_name(channel_name)

    # Check if channel exists in descriptions
    if short_name not in descriptions['channels']:
        raise ValueError(f"Unknown channel: {short_name}. "
                        f"Available channels: {list(descriptions['channels'].keys())}")

    ch_info = descriptions['channels'][short_name]

    # Get system description
    system_desc = descriptions.get('system_description', '').strip()

    # Get channel info fields
    location = ch_info.get('location', '')
    findings = ch_info.get('findings', [])

    # Add relevant general findings based on channel location
    general_findings = get_relevant_general_findings(short_name, descriptions)
    all_findings = findings + general_findings

    findings_summary = generate_findings_summary(all_findings)
    findings_detail = generate_findings_detail(all_findings)

    # Use channel-only template
    template = descriptions.get('text_template_channel_only', None)

    if template:
        # Format the template with available fields
        return template.format(
            system_description=system_desc,
            channel_name=short_name,
            location=location,
            findings_summary=findings_summary,
            findings_detail=findings_detail
        )
    else:
        # Fallback: simple format
        return f"Channel {short_name} ({location}). Findings: {findings_summary}"


def generate_all_channel_infos(
    channel_names: List[str],
    descriptions: Optional[Dict] = None
) -> List[str]:
    """
    Generate channel info texts for all channels.

    Args:
        channel_names: List of channel names like ["FP1", "FP2", ...]
                      or ["EEG FP1-REF", "EEG FP2-REF", ...]
        descriptions: Loaded yaml dict (optional, will load if None)

    Returns:
        List of C channel info text strings, one per channel
    """
    if descriptions is None:
        descriptions = load_channel_descriptions()

    texts = []
    for ch_name in channel_names:
        text = generate_channel_info_only(ch_name, descriptions)
        texts.append(text)

    return texts


def get_channel_location(channel_name: str, descriptions: Optional[Dict] = None) -> str:
    """
    Get location description for a channel.

    Args:
        channel_name: Channel name like "FP1" or "EEG FP1-REF"
        descriptions: Loaded yaml dict

    Returns:
        Location string like "Left Frontal Pole"
    """
    if descriptions is None:
        descriptions = load_channel_descriptions()

    short_name = parse_short_name(channel_name)

    if short_name not in descriptions['channels']:
        raise ValueError(f"Unknown channel: {short_name}")

    return descriptions['channels'][short_name]['location']


_cached_channel_infos: Dict[str, str] = {}


def get_cached_channel_info(channel_name: str, descriptions: Optional[Dict] = None) -> str:
    """
    Get cached channel info to avoid repeated generation.
    Channel info is static, so it can be cached permanently.

    Args:
        channel_name: Channel name like "FP1" or "EEG FP1-REF"
        descriptions: Loaded yaml dict

    Returns:
        Cached channel info text string
    """
    global _cached_channel_infos

    short_name = parse_short_name(channel_name)

    if short_name not in _cached_channel_infos:
        if descriptions is None:
            descriptions = get_cached_descriptions()
        _cached_channel_infos[short_name] = generate_channel_info_only(short_name, descriptions)

    return _cached_channel_infos[short_name]


def get_all_cached_channel_infos(
    channel_names: List[str],
    descriptions: Optional[Dict] = None
) -> List[str]:
    """
    Get cached channel infos for all channels.

    Args:
        channel_names: List of channel names
        descriptions: Loaded yaml dict

    Returns:
        List of cached channel info text strings
    """
    if descriptions is None:
        descriptions = get_cached_descriptions()

    return [get_cached_channel_info(ch_name, descriptions) for ch_name in channel_names]


def clear_channel_info_cache():
    """Clear the cached channel infos."""
    global _cached_channel_infos
    _cached_channel_infos = {}


# Cached descriptions for efficiency
_cached_descriptions = None


def get_cached_descriptions() -> Dict:
    """
    Get cached channel descriptions to avoid repeated file I/O.

    Returns:
        Cached descriptions dictionary
    """
    global _cached_descriptions
    if _cached_descriptions is None:
        _cached_descriptions = load_channel_descriptions()
    return _cached_descriptions


def clear_cache():
    """Clear all caches."""
    global _cached_descriptions, _cached_channel_infos
    _cached_descriptions = None
    _cached_channel_infos = {}


if __name__ == '__main__':
    # Test the functions
    print("Testing channel text generation...")

    # Test parse_short_name
    test_names = ["EEG FP1-REF", "EEG T3-REF", "FP1", "CZ", "EEG CZ-REF"]
    print("\nparse_short_name tests:")
    for name in test_names:
        print(f"  {name} → {parse_short_name(name)}")

    # Test generate_channel_info_only
    print("\ngenerate_channel_info_only test:")
    channel_names = ["FP1", "T3", "O1", "CZ"]
    for ch in channel_names:
        info = generate_channel_info_only(ch)
        print(f"  {ch}: {info}")

    # Test get_channel_location
    print("\nget_channel_location test:")
    for ch in channel_names:
        loc = get_channel_location(ch)
        print(f"  {ch}: {loc}")

    # Test cached functions
    print("\nCached channel info test:")
    cached = get_all_cached_channel_infos(["FP1", "FP2", "T3"])
    for ch, info in zip(["FP1", "FP2", "T3"], cached):
        print(f"  {ch}: {info}")
