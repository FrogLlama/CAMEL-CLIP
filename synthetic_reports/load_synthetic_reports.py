"""
Utility functions for loading and using synthetic reports in zero-shot inference

This module provides functions to load pre-generated synthetic reports
and create ensemble text prototypes for zero-shot classification.
"""

from pathlib import Path
from typing import Dict, List
import torch
import torch.nn.functional as F


# Available tasks and their class names
TASK_CLASSES = {
    'pathological': ['normal', 'abnormal'],
    'gender': ['male', 'female'],
    'under_50': ['under_50', 'over_50'],
    'epilep': ['no_epilepsy', 'epilepsy'],
    'seizure': ['no_seizure', 'seizure'],
    'medication': ['no_medication', 'medication'],
    # Additional tasks for downstream datasets
    'depression': ['normal', 'mdd'],
}


def load_synthetic_reports(task_name: str, class_name: str,
                          reports_dir: str = None) -> List[str]:
    """
    Load pre-generated synthetic reports for a specific task and class

    Args:
        task_name: Name of the task (e.g., 'pathological')
        class_name: Class label (e.g., 'normal', 'abnormal')
        reports_dir: Directory containing generated reports (default: ./generated)

    Returns:
        List of report texts
    """
    if reports_dir is None:
        reports_dir = Path(__file__).parent / 'generated'
    else:
        reports_dir = Path(reports_dir)

    report_file = reports_dir / f"{task_name}_{class_name}_reports.txt"

    if not report_file.exists():
        raise FileNotFoundError(f"Report file not found: {report_file}")

    with open(report_file, 'r') as f:
        content = f.read()

    # Split by separator
    separator = "\n\n" + "="*80 + "\n\n"
    reports = content.split(separator)

    # Filter out empty reports
    reports = [r.strip() for r in reports if r.strip()]

    return reports


def extract_text_embeddings(text_list: List[str], model, tokenizer, device,
                           max_length: int = 512, batch_size: int = 32) -> torch.Tensor:
    """
    Extract text embeddings for a list of texts

    Args:
        text_list: List of text strings
        model: Text encoder model (should have encode_text method)
        tokenizer: Tokenizer for the model
        device: Device to run inference on
        max_length: Maximum token length
        batch_size: Batch size for encoding

    Returns:
        Tensor of shape (n_texts, embedding_dim)
    """
    all_embeddings = []

    for i in range(0, len(text_list), batch_size):
        batch_texts = text_list[i:i+batch_size]

        # Tokenize
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        ).to(device)

        # Extract embeddings
        with torch.no_grad():
            if hasattr(model, 'encode_text'):
                embeddings = model.encode_text(inputs)
            elif hasattr(model, 'get_text_features'):
                embeddings = model.get_text_features(**inputs)
            else:
                raise AttributeError("Model must have 'encode_text' or 'get_text_features' method")

            # Normalize
            embeddings = F.normalize(embeddings, dim=-1)
            all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def extract_ensemble_prototypes(task_name: str, model, tokenizer, device,
                                n_reports: int = 100,
                                reports_dir: str = None) -> Dict[str, torch.Tensor]:
    """
    Extract ensemble text prototypes from synthetic reports

    This function loads synthetic reports for each class, extracts their embeddings,
    and computes the mean embedding as the prototype for that class.

    Args:
        task_name: Name of the task
        model: Text encoder model
        tokenizer: Tokenizer for the model
        device: Device to run inference on
        n_reports: Number of reports to use per class (default: 100)
        reports_dir: Directory containing synthetic reports

    Returns:
        Dictionary mapping class names to prototype embeddings (normalized)
    """
    class_names = TASK_CLASSES[task_name]
    prototypes = {}

    print(f"\nExtracting ensemble prototypes for task: {task_name}")

    for class_name in class_names:
        # Load synthetic reports
        reports = load_synthetic_reports(task_name, class_name, reports_dir)

        # Limit to n_reports
        reports = reports[:n_reports]

        print(f"  {class_name}: {len(reports)} reports")

        # Extract embeddings
        embeddings = extract_text_embeddings(
            reports, model, tokenizer, device
        )

        # Compute mean as prototype
        prototype = embeddings.mean(dim=0)
        prototype = F.normalize(prototype, dim=-1)

        prototypes[class_name] = prototype

    return prototypes


def zero_shot_classification(eeg_embedding: torch.Tensor,
                             text_prototypes: Dict[str, torch.Tensor],
                             temperature: float = 1.0) -> Dict[str, float]:
    """
    Perform zero-shot classification using text prototypes

    Args:
        eeg_embedding: EEG embedding tensor (normalized)
        text_prototypes: Dictionary of class prototypes
        temperature: Temperature for softmax (default: 1.0)

    Returns:
        Dictionary mapping class names to probabilities
    """
    eeg_embedding = F.normalize(eeg_embedding, dim=-1)

    similarities = {}
    for class_name, prototype in text_prototypes.items():
        # Cosine similarity
        sim = (eeg_embedding @ prototype.to(eeg_embedding.device)) / temperature
        similarities[class_name] = sim.item()

    # Convert to probabilities
    sim_values = torch.tensor(list(similarities.values()))
    probs = F.softmax(sim_values, dim=0)

    predictions = {}
    for i, class_name in enumerate(similarities.keys()):
        predictions[class_name] = probs[i].item()

    return predictions


# Example usage
if __name__ == "__main__":
    # Test loading
    print("Testing synthetic report loading...")

    for task_name in ['pathological', 'gender', 'under_50']:
        print(f"\nTask: {task_name}")
        for class_name in TASK_CLASSES[task_name]:
            reports = load_synthetic_reports(task_name, class_name)
            print(f"  {class_name}: {len(reports)} reports loaded")

            # Show first report snippet
            if reports:
                snippet = reports[0][:200] + "..." if len(reports[0]) > 200 else reports[0]
                print(f"    First report snippet: {snippet}")

    print("\n✓ All synthetic reports loaded successfully!")
