
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import argparse
import numpy as np
import re
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report

from config import TUAB_CHANNELS, TUAB_PREPROCESSED_DIR
from camelclip.models.clip_model_channel_aware import (
    CBraModCLIPChannelAwareSeparate,
    CBraModCLIPChannelAwareSeparateV2G,
)
from camelclip.datasets.tuab_dataset_channel_aware import TUABPatchDatasetChannelAwareSeparate
from camelclip.utils.helpers import set_seed, worker_init_fn
from camelclip.utils.channel_text import get_all_cached_channel_infos, get_cached_descriptions

# Available tasks
AVAILABLE_TASKS = ['pathological', 'gender', 'under_50']


def load_clip_model(checkpoint_path: str):
    """
    Load CLIP model from checkpoint, auto-detecting model type (V2 vs V2G).

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        Tuple of (clip_model, model_type)
        model_type: 'separate' or 'v2g'
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)

    is_v2g = any('report_global_proj' in key for key in state_dict.keys())

    if is_v2g:
        print("  Detected: V2G (Separate + Global) Model")
        clip_model = CBraModCLIPChannelAwareSeparateV2G.load_from_checkpoint(checkpoint_path)
        return clip_model, 'v2g'
    else:
        print("  Detected: V2 (Separate Encoding) Model")
        clip_model = CBraModCLIPChannelAwareSeparate.load_from_checkpoint(checkpoint_path)
        return clip_model, 'separate'


def get_task_config(task_name):
    """Get task configuration including prompts and class names"""
    if task_name == "gender":
        class_names = ['male', 'female']
        fallback_reports = {
            'male': 'gender: M',
            'female': 'gender: F'
        }
        simple_texts = {
            'male': 'This EEG recording is from a male patient.',
            'female': 'This EEG recording is from a female patient.'
        }
        single_prompts = {
            'male': 'The patient is male',
            'female': 'The patient is female'
        }
    elif task_name == "pathological":
        class_names = ['normal', 'abnormal']
        fallback_reports = {
            'normal': 'pathological: False',
            'abnormal': 'pathological: True'
        }
        simple_texts = {
            'normal': 'This is a normal EEG recording.',
            'abnormal': 'This is an abnormal EEG recording.'
        }
        single_prompts = {
            'normal': 'This is a normal recording',
            'abnormal': 'This is an abnormal recording'
        }
    elif task_name == "under_50":
        class_names = ['over_50', 'under_50']
        fallback_reports = {
            'over_50': 'age: 60',
            'under_50': 'age: 30'
        }
        simple_texts = {
            'over_50': 'This EEG recording is from a patient over 50 years old.',
            'under_50': 'This EEG recording is from a patient under 50 years old.'
        }
        single_prompts = {
            'over_50': 'The patient is over 50 years old',
            'under_50': 'The patient is under 50 years old'
        }
    else:
        raise ValueError(f"Unknown task: {task_name}")

    return {
        'class_names': class_names,
        'fallback_reports': fallback_reports,
        'simple_texts': simple_texts,
        'single_prompts': single_prompts
    }


def load_synthetic_reports_safe(task_name: str, class_name: str, n_reports: int = 100):
    """Safely load synthetic reports"""
    try:
        from synthetic_reports.load_synthetic_reports import load_synthetic_reports
        reports = load_synthetic_reports(task_name, class_name)
        return reports[:n_reports]
    except Exception as e:
        print(f"Warning: Could not load synthetic reports for {task_name}/{class_name}: {e}")
        return []


def extract_ensemble_prototype_embeddings_separate(
    model,
    device,
    task_name,
    n_reports=100,
    channel_infos=None
):
    """
    Extract ensemble prototype embeddings from synthetic reports (Separate encoding).

    Returns:
        class_embeddings: dict mapping class_name to normalized embedding tensor
    """
    if channel_infos is None:
        descriptions = get_cached_descriptions()
        channel_infos = get_all_cached_channel_infos(TUAB_CHANNELS, descriptions)

    model.eval()
    task_config = get_task_config(task_name)
    class_names = task_config['class_names']
    fallback_reports = task_config['fallback_reports']

    print(f"\n=== Extracting Ensemble Prototypes for '{task_name}' (Separate) ===")

    class_embeddings = {}

    with torch.no_grad():
        for class_name in class_names:
            # Load synthetic reports
            reports = load_synthetic_reports_safe(task_name, class_name, n_reports)

            if not reports:
                # Fallback to simple prompt
                reports = [fallback_reports[class_name]]
                print(f"  {class_name}: Using fallback prompt")
            else:
                print(f"  {class_name}: Loading {len(reports)} synthetic reports...")

            # Encode each report with channel infos
            all_embeddings = []
            for report in reports:
                # Create batch with single sample
                batch_reports = [report]
                batch_channel_infos = [channel_infos]  # Same channel infos for all

                text_emb = model.text_branch(batch_reports, batch_channel_infos)  # (1, C×32)
                all_embeddings.append(text_emb.squeeze(0))  # (C×32,)

            # Average to get class prototype
            stacked = torch.stack(all_embeddings, dim=0)  # (N, C×32)
            prototype = stacked.mean(dim=0)  # (C×32,)
            prototype = F.normalize(prototype, dim=-1)

            class_embeddings[class_name] = prototype
            print(f"    ✓ Prototype shape: {prototype.shape}")

    print(f"=== Ensemble Prototypes Extracted ===\n")
    return class_embeddings


def extract_simple_text_prototype_embeddings_separate(
    model,
    device,
    task_name,
    channel_infos=None
):
    """
    Extract prototype embeddings using simple one-line texts (Separate encoding).

    Returns:
        class_embeddings: dict mapping class_name to normalized embedding tensor
    """
    if channel_infos is None:
        descriptions = get_cached_descriptions()
        channel_infos = get_all_cached_channel_infos(TUAB_CHANNELS, descriptions)

    model.eval()
    task_config = get_task_config(task_name)
    class_names = task_config['class_names']
    simple_texts = task_config['simple_texts']

    print(f"\n=== Extracting Simple Text Prototypes for '{task_name}' (Separate) ===")

    class_embeddings = {}

    with torch.no_grad():
        for class_name in class_names:
            text = simple_texts[class_name]
            print(f"  {class_name}: \"{text}\"")

            # Encode single text with channel infos
            batch_reports = [text]
            batch_channel_infos = [channel_infos]

            text_emb = model.text_branch(batch_reports, batch_channel_infos)  # (1, C×32)
            prototype = text_emb.squeeze(0)  # (C×32,)
            prototype = F.normalize(prototype, dim=-1)

            class_embeddings[class_name] = prototype
            print(f"    ✓ Prototype shape: {prototype.shape}")

    print(f"=== Simple Text Prototypes Extracted ===\n")
    return class_embeddings


def extract_single_prompt_prototype_embeddings_separate(
    model,
    device,
    task_name,
    channel_infos=None
):
    """
    Extract prototype embeddings using single prompts (Separate encoding).

    Returns:
        class_embeddings: dict mapping class_name to normalized embedding tensor
    """
    if channel_infos is None:
        descriptions = get_cached_descriptions()
        channel_infos = get_all_cached_channel_infos(TUAB_CHANNELS, descriptions)

    model.eval()
    task_config = get_task_config(task_name)
    class_names = task_config['class_names']
    single_prompts = task_config['single_prompts']

    print(f"\n=== Extracting Single Prompt Prototypes for '{task_name}' (Separate) ===")

    class_embeddings = {}

    with torch.no_grad():
        for class_name in class_names:
            text = single_prompts[class_name]
            print(f"  {class_name}: \"{text}\"")

            # Encode single text with channel infos
            batch_reports = [text]
            batch_channel_infos = [channel_infos]

            text_emb = model.text_branch(batch_reports, batch_channel_infos)  # (1, C×32)
            prototype = text_emb.squeeze(0)  # (C×32,)
            prototype = F.normalize(prototype, dim=-1)

            class_embeddings[class_name] = prototype
            print(f"    ✓ Prototype shape: {prototype.shape}")

    print(f"=== Single Prompt Prototypes Extracted ===\n")
    return class_embeddings


def extract_label_for_task(text, task_name):
    """Extract numeric label from text for a specific task"""
    if task_name == "pathological":
        if 'pathological: True' in text:
            return 1  # abnormal
        elif 'pathological: False' in text:
            return 0  # normal
        return None

    elif task_name == "gender":
        if 'gender: F' in text:
            return 1  # female
        elif 'gender: M' in text:
            return 0  # male
        return None

    elif task_name == "under_50":
        match = re.search(r'age: (\d+)', text)
        if match:
            age = int(match.group(1))
            return 1 if age < 50 else 0
        return None

    return None


def evaluate_single_task_separate(
    task_name,
    model,
    dataloader,
    device,
    class_embeddings=None,
    n_reports=100,
    simple_text=False,
    single_prompt=False,
    verbose=True
):
    """
    Evaluate zero-shot classification for a single task (Separate encoding model)
    """
    descriptions = get_cached_descriptions()
    channel_infos = get_all_cached_channel_infos(TUAB_CHANNELS, descriptions)

    # Get class embeddings if not provided
    if class_embeddings is None:
        if single_prompt:
            class_embeddings = extract_single_prompt_prototype_embeddings_separate(
                model, device, task_name, channel_infos
            )
        elif simple_text:
            class_embeddings = extract_simple_text_prototype_embeddings_separate(
                model, device, task_name, channel_infos
            )
        else:
            class_embeddings = extract_ensemble_prototype_embeddings_separate(
                model, device, task_name, n_reports, channel_infos
            )

    task_config = get_task_config(task_name)
    class_names = task_config['class_names']

    if verbose:
        print(f"\n{'='*60}")
        print(f"Task: {task_name}")
        print(f"Classes: {class_names}")
        print(f"{'='*60}")

    model.eval()
    predictions = []
    labels = []
    scores = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {task_name}"):
            eeg_batch, reports, batch_channel_infos, channel_names, sample_ids = batch
            eeg_batch = eeg_batch.to(device)

            # Encode EEG batch
            eeg_embs = model.eeg_branch(eeg_batch, channel_names)  # (B, C×32)

            # Process each sample in batch
            for i in range(len(eeg_embs)):
                # Get label from report
                label = extract_label_for_task(reports[i], task_name)
                if label is None:
                    continue

                # Compute similarities to each class
                eeg_emb = eeg_embs[i]  # (C×32,)
                sims = []
                for class_name in class_names:
                    sim = F.cosine_similarity(
                        eeg_emb.unsqueeze(0),
                        class_embeddings[class_name].unsqueeze(0)
                    ).item()
                    sims.append(sim)

                # Prediction: class with highest similarity
                pred = 1 if sims[1] > sims[0] else 0
                score = sims[1] - sims[0]

                predictions.append(pred)
                labels.append(label)
                scores.append(score)

    if len(labels) == 0:
        print("Warning: No valid samples found!")
        return None

    predictions = np.array(predictions)
    labels = np.array(labels)

    acc = accuracy_score(labels, predictions)
    balanced_acc = balanced_accuracy_score(labels, predictions)

    if verbose:
        print(f"\nResults:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Balanced Accuracy: {balanced_acc:.4f}")
        print(f"  Samples: {len(labels)}")
        print(f"\nLabel distribution:")
        print(f"  True: {np.bincount(labels)}")
        print(f"  Pred: {np.bincount(predictions)}")
        print(f"\nClassification Report:")
        print(classification_report(labels, predictions, target_names=class_names))

    return {
        'task_name': task_name,
        'acc': acc,
        'balanced_acc': balanced_acc,
        'n_samples': len(labels)
    }


def main():
    parser = argparse.ArgumentParser(description='Zero-shot Classification (Separate Encoding)')

    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to pretrained CLIP checkpoint')

    # Data
    parser.add_argument('--split', type=str, default='eval',
                        help='Dataset split (train/val/eval)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)

    # Task
    parser.add_argument('--task', type=str, default='pathological',
                        help='Task name (pathological, gender, under_50, or "all")')

    # Ensemble
    parser.add_argument('--n_reports', type=int, default=100,
                        help='Number of synthetic reports per class')
    parser.add_argument('--simple_text', action='store_true',
                        help='Use simple one-line texts instead of synthetic reports for prototypes')
    parser.add_argument('--single_prompt', action='store_true',
                        help='Use single prompt for each class (e.g., "This is a normal recording")')

    # Device
    parser.add_argument('--gpu', type=int, default=0)

    args = parser.parse_args()

    # Set seed
    set_seed(42)

    # Device
    device = torch.device(f'cuda:{args.gpu}')

    # Load model (auto-detect V2 vs V2G)
    print(f"Loading model from {args.checkpoint}")
    model, model_type = load_clip_model(args.checkpoint)
    model.to(device)
    model.eval()

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    if model_type == 'v2g':
        print(f"Model loaded. Per-channel dim: {model.per_channel_dim}, Global dim: {model.global_dim}")
    else:
        print(f"Model loaded. Per-channel dim: {model.per_channel_dim}")

    # Load dataset
    print(f"\nLoading TUAB {args.split} dataset (Separate encoding)...")
    dataset = TUABPatchDatasetChannelAwareSeparate(
        TUAB_PREPROCESSED_DIR,
        split=args.split,
        channel_shuffle_prob=0.0  # No shuffle for evaluation
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=TUABPatchDatasetChannelAwareSeparate.collate_fn,
        worker_init_fn=worker_init_fn,
    )
    print(f"Dataset size: {len(dataset)}")

    # Determine tasks
    if args.task.lower() == 'all':
        tasks = AVAILABLE_TASKS
    else:
        tasks = [args.task]

    # Evaluate each task
    if args.single_prompt:
        print("Prompt mode: single_prompt")
    elif args.simple_text:
        print("Prompt mode: simple_text")
    else:
        print(f"Prompt mode: ensemble ({args.n_reports} reports)")

    results = {}
    for task_name in tasks:
        result = evaluate_single_task_separate(
            task_name=task_name,
            model=model,
            dataloader=dataloader,
            device=device,
            n_reports=args.n_reports,
            simple_text=args.simple_text,
            single_prompt=args.single_prompt,
            verbose=True
        )
        if result:
            results[task_name] = result

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for task_name, result in results.items():
        print(f"{task_name:15s}: Acc={result['acc']:.4f}, BAcc={result['balanced_acc']:.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
