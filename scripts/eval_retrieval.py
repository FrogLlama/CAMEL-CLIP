# EEG-to-Report Retrieval (Channel-Aware CLIP - V2G Model)
#
#   [Global(64d) | Chan0(32d) | Chan1(32d) | ... | Chan20(32d)]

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
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import TUAB_CHANNELS, TUAB_PREPROCESSED_DIR
from camelclip.models.clip_model_channel_aware import CBraModCLIPChannelAwareSeparateV2G
from camelclip.datasets.tuab_dataset_channel_aware import TUABPatchDatasetChannelAwareSeparate
from camelclip.utils.helpers import set_seed, worker_init_fn
from camelclip.utils.channel_text import generate_all_channel_infos, get_cached_descriptions


ATTRIBUTE_WEIGHTS = {
    'pathological': 0.50,
    'under_50': 0.25,
    'gender': 0.25,
}

# General evaluation attributes
ATTRIBUTE_NAMES = ['pathological', 'gender', 'under_50']

# All labels for success metrics (excluding pathological, gender, under_50, medication)
ALL_LABELS = [
    'epilepsy', 'seizure', 'slowing', 'temporal', 'right_hemisphere', 'focal',
    'left_hemisphere', 'sharp_waves', 'frontal', 'generalized', 'altered_mental_status',
    'tonic_clonic', 'stroke', 'asymmetry', 'migraine', 'excessive_delta',
    'disorganized_background', 'trauma', 'depression', 'attenuation', 'poor_alpha',
    'excessive_beta', 'encephalopathy', 'anxiety', 'syncope', 'metabolic', 'tumor_lesion'
]


def extract_labels_from_report(report: str) -> dict:
    """Extract label values from report text."""
    labels = {}

    # pathological
    if 'pathological: True' in report:
        labels['pathological'] = 1
    elif 'pathological: False' in report:
        labels['pathological'] = 0

    # gender
    if 'gender: F' in report:
        labels['gender'] = 1
    elif 'gender: M' in report:
        labels['gender'] = 0

    # age -> under_50
    match = re.search(r'age: (\d+)', report)
    if match:
        age = int(match.group(1))
        labels['under_50'] = 1 if age < 50 else 0

    # epilepsy (from epileptiform patterns)
    labels['epilepsy'] = 1 if ('epilepsy' in report.lower() or 'epileptiform' in report.lower()) else 0

    # seizure
    labels['seizure'] = 1 if 'seizure' in report.lower() else 0

    # slowing
    labels['slowing'] = 1 if 'slowing' in report.lower() else 0

    # temporal
    labels['temporal'] = 1 if 'temporal' in report.lower() else 0

    # right_hemisphere
    labels['right_hemisphere'] = 1 if 'right' in report.lower() else 0

    # focal
    labels['focal'] = 1 if 'focal' in report.lower() else 0

    # left_hemisphere
    labels['left_hemisphere'] = 1 if 'left' in report.lower() else 0

    # sharp_waves
    labels['sharp_waves'] = 1 if 'sharp' in report.lower() else 0

    # frontal
    labels['frontal'] = 1 if 'frontal' in report.lower() else 0

    # generalized
    labels['generalized'] = 1 if 'generalized' in report.lower() else 0

    # altered_mental_status
    labels['altered_mental_status'] = 1 if 'altered mental' in report.lower() else 0

    # tonic_clonic
    labels['tonic_clonic'] = 1 if 'tonic' in report.lower() or 'clonic' in report.lower() else 0

    # stroke
    labels['stroke'] = 1 if 'stroke' in report.lower() else 0

    # asymmetry
    labels['asymmetry'] = 1 if 'asymmetry' in report.lower() or 'asymmetric' in report.lower() else 0

    # migraine
    labels['migraine'] = 1 if 'migraine' in report.lower() else 0

    # excessive_delta
    labels['excessive_delta'] = 1 if 'delta' in report.lower() else 0

    # disorganized_background
    labels['disorganized_background'] = 1 if 'disorganized' in report.lower() else 0

    # trauma
    labels['trauma'] = 1 if 'trauma' in report.lower() else 0

    # depression
    labels['depression'] = 1 if 'depression' in report.lower() else 0

    # attenuation
    labels['attenuation'] = 1 if 'attenuation' in report.lower() or 'attenuated' in report.lower() else 0

    # poor_alpha
    labels['poor_alpha'] = 1 if 'alpha' in report.lower() and ('poor' in report.lower() or 'reduced' in report.lower()) else 0

    # excessive_beta
    labels['excessive_beta'] = 1 if 'beta' in report.lower() and ('excessive' in report.lower() or 'increased' in report.lower()) else 0

    # encephalopathy
    labels['encephalopathy'] = 1 if 'encephalopathy' in report.lower() else 0

    # anxiety
    labels['anxiety'] = 1 if 'anxiety' in report.lower() else 0

    # syncope
    labels['syncope'] = 1 if 'syncope' in report.lower() else 0

    # metabolic
    labels['metabolic'] = 1 if 'metabolic' in report.lower() else 0

    # tumor_lesion
    labels['tumor_lesion'] = 1 if 'tumor' in report.lower() or 'lesion' in report.lower() else 0

    return labels


def extract_train_report_embeddings(model, train_loader, device, descriptions):
    """
    Train set     ( )

    Args:
        model: CBraModCLIPChannelAwareSeparateV2G instance
        train_loader: Train data loader
        device: torch device
        descriptions: Channel descriptions

    Returns:
        all_report_embs: (N, global_dim + C×per_channel_dim) numpy array
        all_labels: List of N label dicts
        all_reports: list of N report strings
        all_sample_ids: list of N sample IDs
    """
    model.eval()

    all_report_embs = []
    all_labels = []
    all_reports = []
    all_sample_ids = []

    print("\n=== Extracting Train Report Embeddings (Database) ===")

    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Building database"):
            eeg_batch, reports, channel_infos_batch, channel_names_batch, sample_ids = batch

            # Generate text embeddings using text_branch (V2G model)
            # reports: List[str], channel_infos_batch: List[List[str]]
            text_emb = model.text_branch(reports, channel_infos_batch)  # (B, global_dim + C×per_channel_dim)
            text_emb = F.normalize(text_emb, p=2, dim=-1)

            all_report_embs.append(text_emb.cpu().numpy())

            # Extract labels from reports
            for report in reports:
                labels = extract_labels_from_report(report)
                all_labels.append(labels)

            all_reports.extend(reports)
            all_sample_ids.extend(sample_ids)

    # Concatenate all batches
    all_report_embs = np.concatenate(all_report_embs, axis=0)

    print(f"  Database built: {len(all_report_embs)} reports")
    print(f"  Shape: {all_report_embs.shape}")
    print(f"  Label distribution:")
    for attr in ATTRIBUTE_NAMES:
        pos_count = sum(1 for l in all_labels if l.get(attr, 0) == 1)
        print(f"      {attr}: {pos_count}/{len(all_labels)} ({pos_count/len(all_labels)*100:.1f}%)")

    return all_report_embs, all_labels, all_reports, all_sample_ids


def extract_test_eeg_embeddings(model, test_loader, device):
    """
    Test set  EEG   ()

    Args:
        model: CBraModCLIPChannelAwareSeparateV2G instance
        test_loader: Test data loader
        device: torch device

    Returns:
        all_eeg_embs: (N, global_dim + C×per_channel_dim) numpy array
        all_labels: List of N label dicts
        all_sample_ids: list of N sample IDs
        all_reports: list of N report strings
    """
    model.eval()

    all_eeg_embs = []
    all_labels = []
    all_sample_ids = []
    all_reports = []

    print("\n=== Extracting Test EEG Embeddings (Queries) ===")

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Extracting queries"):
            eeg_batch, reports, channel_infos_batch, channel_names_batch, sample_ids = batch
            eeg_batch = eeg_batch.to(device)

            # Extract EEG embeddings using eeg_branch (V2G model)
            eeg_emb = model.eeg_branch(eeg_batch, channel_names_batch)  # (B, global_dim + C×per_channel_dim)
            eeg_emb = F.normalize(eeg_emb, p=2, dim=-1)

            all_eeg_embs.append(eeg_emb.cpu().numpy())

            # Extract labels from reports
            for report in reports:
                labels = extract_labels_from_report(report)
                all_labels.append(labels)

            all_sample_ids.extend(sample_ids)
            all_reports.extend(reports)

    # Concatenate all batches
    all_eeg_embs = np.concatenate(all_eeg_embs, axis=0)

    print(f"  Extracted {len(all_eeg_embs)} test EEG embeddings")
    print(f"  Shape: {all_eeg_embs.shape}")

    return all_eeg_embs, all_labels, all_sample_ids, all_reports


def per_attribute_accuracy(true_labels, retrieved_labels, k):
    """  Top-K   """
    results = {}
    for attr in ATTRIBUTE_NAMES:
        matches = sum(1 for i in range(k) if retrieved_labels[i].get(attr, 0) == true_labels.get(attr, 0))
        results[attr] = matches / k
    return results


def majority_vote_accuracy(true_labels, retrieved_labels, k):
    """  Top-K majority vote   """
    results = {}
    for attr in ATTRIBUTE_NAMES:
        # Count votes for each class
        votes = [retrieved_labels[i].get(attr, 0) for i in range(k)]
        vote_count_1 = sum(votes)
        vote_count_0 = k - vote_count_1

        # Predict based on majority (tie goes to first retrieval)
        if vote_count_1 > vote_count_0:
            predicted = 1
        elif vote_count_1 < vote_count_0:
            predicted = 0
        else:
            predicted = retrieved_labels[0].get(attr, 0)

        results[attr] = 1.0 if predicted == true_labels.get(attr, 0) else 0.0

    return results


def weighted_accuracy(true_labels, retrieved_labels, k):
    """     """
    attr_acc = per_attribute_accuracy(true_labels, retrieved_labels, k)
    weighted_acc = sum(ATTRIBUTE_WEIGHTS[attr] * acc for attr, acc in attr_acc.items())
    return weighted_acc


def exact_partial_match(true_labels, retrieved_labels, k):
    """Exact match partial match  (4  )"""
    exact_matches = 0
    partial_matches_3 = 0
    partial_matches_2 = 0

    for i in range(k):
        matching_attrs = sum(
            1 for attr in ATTRIBUTE_NAMES
            if retrieved_labels[i].get(attr, 0) == true_labels.get(attr, 0)
        )

        if matching_attrs == len(ATTRIBUTE_NAMES):
            exact_matches += 1
        if matching_attrs >= 3:
            partial_matches_3 += 1
        if matching_attrs >= 2:
            partial_matches_2 += 1

    return (exact_matches / k, partial_matches_3 / k, partial_matches_2 / k)


def mrr_per_attribute(true_labels, retrieved_labels):
    """  MRR (  )"""
    results = {}
    for attr in ATTRIBUTE_NAMES:
        for rank, ret_label in enumerate(retrieved_labels, start=1):
            if ret_label.get(attr, 0) == true_labels.get(attr, 0):
                results[attr] = 1.0 / rank
                break
        else:
            results[attr] = 0.0
    return results


def critical_attribute_success(true_labels, retrieved_labels, k, critical_attr='pathological'):
    """   Top-K  ?"""
    for i in range(k):
        if retrieved_labels[i].get(critical_attr, 0) == true_labels.get(critical_attr, 0):
            return 1.0
    return 0.0


def positive_retrieval_success(true_labels, retrieved_labels, k, attr):
    """  Top-K    ?"""
    if true_labels.get(attr, 0) != 1:
        return None

    for i in range(k):
        if retrieved_labels[i].get(attr, 0) == 1:
            return 1.0
    return 0.0


def negative_retrieval_success(true_labels, retrieved_labels, k, attr):
    """  Top-K    ?"""
    if true_labels.get(attr, 0) != 0:
        return None

    for i in range(k):
        if retrieved_labels[i].get(attr, 0) == 1:
            return 0.0
    return 1.0


def multi_attribute_match_rate(true_labels, retrieved_labels, k):
    """
       

     retrieved report      

    Returns:
        dict: {
            'avg_matching_attrs':    ,
            'match_1_rate':  1  ,
            'match_2_rate':  2  ,
            'match_3_rate':  3  ,
            'match_4_rate': 4    (exact match),
        }
    """
    total_attrs = len(ATTRIBUTE_NAMES)
    matching_counts = []

    for i in range(k):
        matches = sum(
            1 for attr in ATTRIBUTE_NAMES
            if retrieved_labels[i].get(attr, 0) == true_labels.get(attr, 0)
        )
        matching_counts.append(matches)

    return {
        'avg_matching_attrs': np.mean(matching_counts),
        'match_1_rate': sum(1 for m in matching_counts if m >= 1) / k,
        'match_2_rate': sum(1 for m in matching_counts if m >= 2) / k,
        'match_3_rate': sum(1 for m in matching_counts if m >= 3) / k,
        'match_4_rate': sum(1 for m in matching_counts if m >= total_attrs) / k,
    }


def compute_balanced_accuracy(y_true, y_pred):
    """
    Balanced Accuracy : (TPR + TNR) / 2

        
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # True Positive Rate (Sensitivity/Recall)
    pos_mask = y_true == 1
    if pos_mask.sum() > 0:
        tpr = (y_pred[pos_mask] == 1).sum() / pos_mask.sum()
    else:
        tpr = 0.0

    # True Negative Rate (Specificity)
    neg_mask = y_true == 0
    if neg_mask.sum() > 0:
        tnr = (y_pred[neg_mask] == 0).sum() / neg_mask.sum()
    else:
        tnr = 0.0

    balanced_acc = (tpr + tnr) / 2.0
    return balanced_acc, tpr, tnr


def compute_retrieval_precision_recall_at_k(true_label, retrieved_labels, k, attr):
    """
     Retrieval Precision@K, Recall@K 

    Precision@K = (Top-K    ) / K
    Recall@K = (Top-K    ) / (   )

     " " query    

    Args:
        true_label: Query true label dict
        retrieved_labels: Top-K retrieved documents label list
        k: K value
        attr:  

    Returns:
        precision_at_k: Precision@K
        recall_at_k: Recall@K (database   , Top-K  )
        num_relevant: Top-K    
    """
    query_value = true_label.get(attr, 0)

    num_relevant_in_k = sum(
        1 for i in range(min(k, len(retrieved_labels)))
        if retrieved_labels[i].get(attr, 0) == query_value
    )

    precision_at_k = num_relevant_in_k / k

    return precision_at_k, num_relevant_in_k


def retrieve_and_evaluate(
    test_eeg_embs,
    test_labels,
    test_sample_ids,
    test_reports,
    train_report_embs,
    train_labels,
    train_reports,
    train_sample_ids,
    k_values=[1, 5, 10],
    save_dir=None,
):
    """EEG → Report    """
    print("\n=== EEG-to-Report Retrieval (V2G) ===")
    print(f"Query: {len(test_eeg_embs)} test EEGs")
    print(f"Database: {len(train_report_embs)} train reports")

    # Compute similarities
    print("\nComputing similarities...")
    similarities = test_eeg_embs @ train_report_embs.T  # (N_test, N_train)

    # Get Top-K indices with deduplication
    max_k = max(k_values)
    initial_candidates = min(500, len(train_report_embs))
    top_candidates = np.argsort(similarities, axis=1)[:, ::-1][:, :initial_candidates]

    def extract_subject_id(sample_id):
        """Extract subject ID from sample_id"""
        parts = sample_id.split('_')
        return parts[0] if len(parts) >= 1 else sample_id

    # Deduplicate based on subject ID
    print("\nDeduplicating reports by subject...")
    top_k_indices = []
    for i in range(len(test_eeg_embs)):
        seen_subjects = set()
        unique_indices = []

        for idx in top_candidates[i]:
            subject_id = extract_subject_id(train_sample_ids[idx])
            if subject_id not in seen_subjects:
                seen_subjects.add(subject_id)
                unique_indices.append(idx)
                if len(unique_indices) >= max_k:
                    break

        while len(unique_indices) < max_k:
            unique_indices.append(-1)

        top_k_indices.append(unique_indices)

    top_k_indices = np.array(top_k_indices)
    print(f"  Deduplicated to unique subjects")

    # Collect metrics
    all_metrics = {k: defaultdict(list) for k in k_values}

    print("\nEvaluating...")
    for i in tqdm(range(len(test_eeg_embs)), desc="Evaluating queries"):
        true_label = test_labels[i]
        retrieved_indices = top_k_indices[i]

        # Filter out -1 padding indices
        valid_indices = [idx for idx in retrieved_indices if idx >= 0]
        retrieved_labels_list = [train_labels[idx] for idx in valid_indices]

        for k in k_values:
            actual_k = min(k, len(retrieved_labels_list))
            if actual_k == 0:
                continue

            # Per-attribute accuracy
            attr_acc = per_attribute_accuracy(true_label, retrieved_labels_list, actual_k)
            for attr, acc in attr_acc.items():
                all_metrics[k][f'{attr}_acc'].append(acc)

                # Store separately for positive/negative queries
                if true_label.get(attr, 0) == 1:
                    all_metrics[k][f'{attr}_acc_pos'].append(acc)
                else:
                    all_metrics[k][f'{attr}_acc_neg'].append(acc)

            # Majority vote accuracy
            majority_acc = majority_vote_accuracy(true_label, retrieved_labels_list, actual_k)
            for attr, acc in majority_acc.items():
                all_metrics[k][f'{attr}_majority_vote'].append(acc)

                if true_label.get(attr, 0) == 1:
                    all_metrics[k][f'{attr}_majority_vote_pos'].append(acc)
                else:
                    all_metrics[k][f'{attr}_majority_vote_neg'].append(acc)

            # Store predictions for balanced accuracy calculation
            # Top-1 prediction (first retrieved report)
            for attr in ATTRIBUTE_NAMES:
                top1_pred = retrieved_labels_list[0].get(attr, 0)
                all_metrics[k][f'{attr}_top1_true'].append(true_label.get(attr, 0))
                all_metrics[k][f'{attr}_top1_pred'].append(top1_pred)

                # Majority vote prediction
                votes = [retrieved_labels_list[j].get(attr, 0) for j in range(actual_k)]
                vote_count_1 = sum(votes)
                vote_count_0 = actual_k - vote_count_1
                if vote_count_1 > vote_count_0:
                    mv_pred = 1
                elif vote_count_1 < vote_count_0:
                    mv_pred = 0
                else:
                    mv_pred = retrieved_labels_list[0].get(attr, 0)
                all_metrics[k][f'{attr}_mv_true'].append(true_label.get(attr, 0))
                all_metrics[k][f'{attr}_mv_pred'].append(mv_pred)

            # Weighted accuracy
            w_acc = weighted_accuracy(true_label, retrieved_labels_list, actual_k)
            all_metrics[k]['weighted_acc'].append(w_acc)

            # Exact/partial match
            exact, partial_3, partial_2 = exact_partial_match(true_label, retrieved_labels_list, actual_k)
            all_metrics[k]['exact_match'].append(exact)
            all_metrics[k]['partial_match_3'].append(partial_3)
            all_metrics[k]['partial_match_2'].append(partial_2)

            # Critical attribute success
            critical_success = critical_attribute_success(true_label, retrieved_labels_list, actual_k)
            all_metrics[k]['pathological_success'].append(critical_success)

            # Multi-attribute match rate
            match_rates = multi_attribute_match_rate(true_label, retrieved_labels_list, actual_k)
            all_metrics[k]['avg_matching_attrs'].append(match_rates['avg_matching_attrs'])
            all_metrics[k]['match_1_rate'].append(match_rates['match_1_rate'])
            all_metrics[k]['match_2_rate'].append(match_rates['match_2_rate'])
            all_metrics[k]['match_3_rate'].append(match_rates['match_3_rate'])
            all_metrics[k]['match_4_rate'].append(match_rates['match_4_rate'])

            # Success metrics for all labels
            for attr_name in ALL_LABELS:
                pos_success = positive_retrieval_success(true_label, retrieved_labels_list, actual_k, attr_name)
                if pos_success is not None:
                    all_metrics[k][f'{attr_name}_positive_success'].append(pos_success)

                neg_success = negative_retrieval_success(true_label, retrieved_labels_list, actual_k, attr_name)
                if neg_success is not None:
                    all_metrics[k][f'{attr_name}_negative_success'].append(neg_success)

            # Retrieval Precision@K for each attribute
            for attr in ATTRIBUTE_NAMES:
                precision_at_k, num_relevant = compute_retrieval_precision_recall_at_k(
                    true_label, retrieved_labels_list, actual_k, attr
                )
                all_metrics[k][f'{attr}_precision_at_k'].append(precision_at_k)

        # MRR per attribute
        if 'mrr' not in all_metrics:
            all_metrics['mrr'] = defaultdict(list)

        mrr_scores = mrr_per_attribute(true_label, retrieved_labels_list)
        for attr, mrr in mrr_scores.items():
            all_metrics['mrr'][f'{attr}_mrr'].append(mrr)

    # Aggregate metrics
    print("\n=== Aggregating Results ===")
    results = {}

    for k in k_values:
        results[f'k={k}'] = {}
        for metric_name, values in all_metrics[k].items():
            if len(values) > 0:
                results[f'k={k}'][metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'n': len(values),
                }

    # MRR
    results['mrr'] = {}
    for metric_name, values in all_metrics['mrr'].items():
        if len(values) > 0:
            results['mrr'][metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
            }

    # Balanced success rates
    for k in k_values:
        for attr_name in ALL_LABELS:
            pos_key = f'{attr_name}_positive_success'
            neg_key = f'{attr_name}_negative_success'

            if pos_key in results[f'k={k}'] and neg_key in results[f'k={k}']:
                pos_mean = results[f'k={k}'][pos_key]['mean']
                neg_mean = results[f'k={k}'][neg_key]['mean']
                balanced_mean = (pos_mean + neg_mean) / 2.0
                results[f'k={k}'][f'{attr_name}_balanced_success'] = {
                    'mean': balanced_mean,
                    'std': 0.0,
                    'n': 0,
                }

    # Compute balanced accuracy for each K (Top-1 and Majority Vote)
    print("\n=== Computing Balanced Accuracy per K ===")
    results['balanced_accuracy'] = {}

    for k in k_values:
        results['balanced_accuracy'][f'k={k}'] = {
            'top1': {},
            'majority_vote': {}
        }

        for attr in ATTRIBUTE_NAMES:
            # Top-1 based balanced accuracy
            y_true_top1 = all_metrics[k][f'{attr}_top1_true']
            y_pred_top1 = all_metrics[k][f'{attr}_top1_pred']
            if len(y_true_top1) > 0:
                bal_acc, tpr, tnr = compute_balanced_accuracy(y_true_top1, y_pred_top1)
                results['balanced_accuracy'][f'k={k}']['top1'][attr] = {
                    'balanced_acc': bal_acc,
                    'tpr': tpr,
                    'tnr': tnr,
                }

            # Majority vote based balanced accuracy
            y_true_mv = all_metrics[k][f'{attr}_mv_true']
            y_pred_mv = all_metrics[k][f'{attr}_mv_pred']
            if len(y_true_mv) > 0:
                bal_acc, tpr, tnr = compute_balanced_accuracy(y_true_mv, y_pred_mv)
                results['balanced_accuracy'][f'k={k}']['majority_vote'][attr] = {
                    'balanced_acc': bal_acc,
                    'tpr': tpr,
                    'tnr': tnr,
                }

    # Compute Retrieval Precision@K
    print("\n=== Computing Retrieval Precision@K ===")
    results['precision_at_k'] = {}

    for k in k_values:
        results['precision_at_k'][f'k={k}'] = {}
        for attr in ATTRIBUTE_NAMES:
            precision_values = all_metrics[k].get(f'{attr}_precision_at_k', [])
            if len(precision_values) > 0:
                results['precision_at_k'][f'k={k}'][attr] = {
                    'mean': np.mean(precision_values),
                    'std': np.std(precision_values),
                }

    # Print balanced accuracy summary
    print("\n=== Balanced Accuracy Summary ===")

    print("\n## Top-1 Based Balanced Accuracy")
    print("\n| Attribute    |", end="")
    for k in k_values:
        print(f" K={k} |", end="")
    print()
    print("|--------------|" + "-----|" * len(k_values))
    for attr in ATTRIBUTE_NAMES:
        row = f"| {attr:12s} |"
        for k in k_values:
            if attr in results['balanced_accuracy'][f'k={k}']['top1']:
                ba = results['balanced_accuracy'][f'k={k}']['top1'][attr]['balanced_acc']
                row += f" {ba:.3f} |"
            else:
                row += " N/A |"
        print(row)

    print("\n## Majority Vote Based Balanced Accuracy")
    print("\n| Attribute    |", end="")
    for k in k_values:
        print(f" K={k} |", end="")
    print()
    print("|--------------|" + "-----|" * len(k_values))
    for attr in ATTRIBUTE_NAMES:
        row = f"| {attr:12s} |"
        for k in k_values:
            if attr in results['balanced_accuracy'][f'k={k}']['majority_vote']:
                ba = results['balanced_accuracy'][f'k={k}']['majority_vote'][attr]['balanced_acc']
                row += f" {ba:.3f} |"
            else:
                row += " N/A |"
        print(row)

    # Print Retrieval Precision@K summary
    print("\n=== Retrieval Precision@K Summary ===")
    print("\n| Attribute    |", end="")
    for k in k_values:
        print(f" P@{k} |", end="")
    print()
    print("|--------------|" + "-------|" * len(k_values))
    for attr in ATTRIBUTE_NAMES:
        row = f"| {attr:12s} |"
        for k in k_values:
            if attr in results['precision_at_k'].get(f'k={k}', {}):
                prec = results['precision_at_k'][f'k={k}'][attr]['mean']
                row += f" {prec:.3f} |"
            else:
                row += " N/A |"
        print(row)

    # Print results
    print_results(results, k_values)

    # Compute confusion matrices (Top-1, K=1)
    print("\n=== Confusion Matrices (Top-1, K=1) ===")
    confusion_matrices = {}

    for attr in ATTRIBUTE_NAMES:
        y_true = all_metrics[1][f'{attr}_top1_true'] if 1 in k_values else all_metrics[k_values[0]][f'{attr}_top1_true']
        y_pred = all_metrics[1][f'{attr}_top1_pred'] if 1 in k_values else all_metrics[k_values[0]][f'{attr}_top1_pred']

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        cm = confusion_matrix(y_true, y_pred)
        confusion_matrices[attr] = cm

        bal_acc = results['balanced_accuracy']['k=1']['top1'][attr]['balanced_acc'] if 1 in k_values else 0
        tpr = results['balanced_accuracy']['k=1']['top1'][attr]['tpr'] if 1 in k_values else 0
        tnr = results['balanced_accuracy']['k=1']['top1'][attr]['tnr'] if 1 in k_values else 0

        print(f"\n{attr}:")
        print(cm)

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            print(f"  TPR (Sensitivity): {tpr:.3f}")
            print(f"  TNR (Specificity): {tnr:.3f}")
            print(f"  FPR (False Positive Rate): {fpr:.3f}")
            print(f"  Balanced Accuracy: {bal_acc:.3f}")

    # Save results
    if save_dir:
        save_results(results, confusion_matrices, k_values, save_dir)
        save_detailed_examples(
            test_labels[:100],
            test_sample_ids[:100],
            test_reports[:100],
            train_labels,
            train_sample_ids,
            train_reports,
            top_k_indices[:100],
            save_dir,
            k=5
        )

    return results, confusion_matrices


def print_results(results, k_values):
    """Print evaluation results"""
    print("\n" + "="*80)
    print("EEG-to-Report Retrieval Results (Channel-Aware CLIP V2G)")
    print("="*80)

    # Per-Attribute Accuracy
    print("\n## Per-Attribute Accuracy - Overall")
    print("\n| Attribute    | K=1 | K=5 | K=10 |")
    print("|--------------|-----|-----|------|")
    for attr in ATTRIBUTE_NAMES:
        row = f"| {attr:12s} |"
        for k in k_values:
            if f'{attr}_acc' in results[f'k={k}']:
                mean = results[f'k={k}'][f'{attr}_acc']['mean']
                row += f" {mean:.3f} |"
            else:
                row += " N/A |"
        print(row)

    # Majority Vote Accuracy
    print("\n## Majority Vote Accuracy - Overall")
    print("\n| Attribute    | K=1 | K=5 | K=10 |")
    print("|--------------|-----|-----|------|")
    for attr in ATTRIBUTE_NAMES:
        row = f"| {attr:12s} |"
        for k in k_values:
            if f'{attr}_majority_vote' in results[f'k={k}']:
                mean = results[f'k={k}'][f'{attr}_majority_vote']['mean']
                row += f" {mean:.3f} |"
            else:
                row += " N/A |"
        print(row)

    # Weighted Accuracy
    print("\n## Weighted Accuracy")
    print("\n| Metric | K=1 | K=5 | K=10 |")
    print("|--------|-----|-----|------|")
    row = "| Weighted Acc |"
    for k in k_values:
        if 'weighted_acc' in results[f'k={k}']:
            mean = results[f'k={k}']['weighted_acc']['mean']
            row += f" {mean:.3f} |"
        else:
            row += " N/A |"
    print(row)

    # Match Quality
    print("\n## Match Quality")
    print("\n| Match Type | K=1 | K=5 | K=10 |")
    print("|------------|-----|-----|------|")

    row = "| Exact (4/4) |"
    for k in k_values:
        if 'exact_match' in results[f'k={k}']:
            mean = results[f'k={k}']['exact_match']['mean']
            row += f" {mean:.3f} |"
        else:
            row += " N/A |"
    print(row)

    row = "| Partial (>=3/4) |"
    for k in k_values:
        if 'partial_match_3' in results[f'k={k}']:
            mean = results[f'k={k}']['partial_match_3']['mean']
            row += f" {mean:.3f} |"
        else:
            row += " N/A |"
    print(row)

    # Multi-Attribute Match Rate
    print("\n## Multi-Attribute Match Rate")
    print("\n| Metric | K=1 | K=5 | K=10 |")
    print("|--------|-----|-----|------|")

    row = "| Avg Matching Attrs |"
    for k in k_values:
        if 'avg_matching_attrs' in results[f'k={k}']:
            mean = results[f'k={k}']['avg_matching_attrs']['mean']
            row += f" {mean:.2f} |"
        else:
            row += " N/A |"
    print(row)

    for match_n in [1, 2, 3, 4]:
        row = f"| >= {match_n}/4 Match Rate |"
        for k in k_values:
            if f'match_{match_n}_rate' in results[f'k={k}']:
                mean = results[f'k={k}'][f'match_{match_n}_rate']['mean']
                row += f" {mean:.3f} |"
            else:
                row += " N/A |"
        print(row)

    # Pathological Success
    print("\n## Clinical Safety - Pathological Success")
    print("\n| Metric | K=1 | K=5 | K=10 |")
    print("|--------|-----|-----|------|")
    row = "| Success Rate |"
    for k in k_values:
        if 'pathological_success' in results[f'k={k}']:
            mean = results[f'k={k}']['pathological_success']['mean']
            row += f" {mean:.3f} ({mean*100:.1f}%) |"
        else:
            row += " N/A |"
    print(row)

    # MRR per Attribute
    print("\n## MRR per Attribute")
    print("\n| Attribute    | MRR |")
    print("|--------------|-----|")
    for attr in ATTRIBUTE_NAMES:
        if f'{attr}_mrr' in results['mrr']:
            mean = results['mrr'][f'{attr}_mrr']['mean']
            print(f"| {attr:12s} | {mean:.3f} |")


def save_results(results, confusion_matrices, k_values, save_dir):
    """Save results to files"""
    os.makedirs(save_dir, exist_ok=True)

    # Save metrics to markdown
    with open(os.path.join(save_dir, 'eeg_to_report_metrics_v2g.md'), 'w') as f:
        f.write("# EEG-to-Report Retrieval Results (Channel-Aware CLIP V2G)\n\n")

        # Per-Attribute Accuracy
        f.write("## Per-Attribute Accuracy - Overall\n\n")
        f.write("| Attribute |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|-----------|" + "--------|" * len(k_values) + "\n")
        for attr in ATTRIBUTE_NAMES:
            row = f"| {attr} |"
            for k in k_values:
                if f'{attr}_acc' in results[f'k={k}']:
                    mean = results[f'k={k}'][f'{attr}_acc']['mean']
                    row += f" {mean:.4f} |"
                else:
                    row += " N/A |"
            f.write(row + "\n")

        # Majority Vote Accuracy
        f.write("\n## Majority Vote Accuracy - Overall\n\n")
        f.write("| Attribute |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|-----------|" + "--------|" * len(k_values) + "\n")
        for attr in ATTRIBUTE_NAMES:
            row = f"| {attr} |"
            for k in k_values:
                if f'{attr}_majority_vote' in results[f'k={k}']:
                    mean = results[f'k={k}'][f'{attr}_majority_vote']['mean']
                    row += f" {mean:.4f} |"
                else:
                    row += " N/A |"
            f.write(row + "\n")

        # Weighted Accuracy
        f.write("\n## Weighted Accuracy\n\n")
        f.write("| Metric |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|--------|" + "--------|" * len(k_values) + "\n")
        row = "| Weighted Acc |"
        for k in k_values:
            if 'weighted_acc' in results[f'k={k}']:
                mean = results[f'k={k}']['weighted_acc']['mean']
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        # Match Quality
        f.write("\n## Match Quality\n\n")
        f.write("| Match Type |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|------------|" + "--------|" * len(k_values) + "\n")

        row = "| Exact (4/4) |"
        for k in k_values:
            if 'exact_match' in results[f'k={k}']:
                mean = results[f'k={k}']['exact_match']['mean']
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        row = "| Partial (>=3/4) |"
        for k in k_values:
            if 'partial_match_3' in results[f'k={k}']:
                mean = results[f'k={k}']['partial_match_3']['mean']
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        row = "| Partial (>=2/4) |"
        for k in k_values:
            if 'partial_match_2' in results[f'k={k}']:
                mean = results[f'k={k}']['partial_match_2']['mean']
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        # Multi-Attribute Match Rate
        f.write("\n## Multi-Attribute Match Rate\n\n")
        f.write("| Metric |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|--------|" + "--------|" * len(k_values) + "\n")

        row = "| Avg Matching Attrs |"
        for k in k_values:
            if 'avg_matching_attrs' in results[f'k={k}']:
                mean = results[f'k={k}']['avg_matching_attrs']['mean']
                row += f" {mean:.4f} |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        for match_n in [1, 2, 3, 4]:
            row = f"| >= {match_n}/4 Match Rate |"
            for k in k_values:
                if f'match_{match_n}_rate' in results[f'k={k}']:
                    mean = results[f'k={k}'][f'match_{match_n}_rate']['mean']
                    row += f" {mean:.4f} |"
                else:
                    row += " N/A |"
            f.write(row + "\n")

        # Clinical Safety - Pathological Success
        f.write("\n## Clinical Safety - Pathological Success\n\n")
        f.write("| Metric |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|--------|" + "--------|" * len(k_values) + "\n")
        row = "| Success Rate |"
        for k in k_values:
            if 'pathological_success' in results[f'k={k}']:
                mean = results[f'k={k}']['pathological_success']['mean']
                row += f" {mean:.4f} ({mean*100:.2f}%) |"
            else:
                row += " N/A |"
        f.write(row + "\n")

        # MRR per Attribute
        f.write("\n## MRR per Attribute\n\n")
        f.write("| Attribute | MRR |\n")
        f.write("|-----------|--------|\n")
        for attr in ATTRIBUTE_NAMES:
            if 'mrr' in results and f'{attr}_mrr' in results['mrr']:
                mean = results['mrr'][f'{attr}_mrr']['mean']
                f.write(f"| {attr} | {mean:.4f} |\n")

        # Balanced Accuracy - Top-1 Based
        f.write("\n## Balanced Accuracy (Top-1 Based)\n\n")
        f.write("| Attribute |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|-----------|" + "--------|" * len(k_values) + "\n")
        if 'balanced_accuracy' in results:
            for attr in ATTRIBUTE_NAMES:
                row = f"| {attr} |"
                for k in k_values:
                    if f'k={k}' in results['balanced_accuracy'] and attr in results['balanced_accuracy'][f'k={k}']['top1']:
                        ba = results['balanced_accuracy'][f'k={k}']['top1'][attr]['balanced_acc']
                        row += f" {ba:.4f} |"
                    else:
                        row += " N/A |"
                f.write(row + "\n")

        # Balanced Accuracy - Top-1 Based with TPR/TNR details
        f.write("\n### Top-1 Based Details (K=1)\n\n")
        f.write("| Attribute | Balanced Acc | TPR | TNR |\n")
        f.write("|-----------|--------------|--------|--------|\n")
        if 'balanced_accuracy' in results and 'k=1' in results['balanced_accuracy']:
            for attr in ATTRIBUTE_NAMES:
                if attr in results['balanced_accuracy']['k=1']['top1']:
                    ba = results['balanced_accuracy']['k=1']['top1'][attr]
                    f.write(f"| {attr} | {ba['balanced_acc']:.4f} | {ba['tpr']:.4f} | {ba['tnr']:.4f} |\n")

        # Balanced Accuracy - Majority Vote Based
        f.write("\n## Balanced Accuracy (Majority Vote Based)\n\n")
        f.write("| Attribute |")
        for k in k_values:
            f.write(f" K={k} |")
        f.write("\n")
        f.write("|-----------|" + "--------|" * len(k_values) + "\n")
        if 'balanced_accuracy' in results:
            for attr in ATTRIBUTE_NAMES:
                row = f"| {attr} |"
                for k in k_values:
                    if f'k={k}' in results['balanced_accuracy'] and attr in results['balanced_accuracy'][f'k={k}']['majority_vote']:
                        ba = results['balanced_accuracy'][f'k={k}']['majority_vote'][attr]['balanced_acc']
                        row += f" {ba:.4f} |"
                    else:
                        row += " N/A |"
                f.write(row + "\n")

        # Majority Vote Based Details for each K
        for k in k_values:
            f.write(f"\n### Majority Vote Based Details (K={k})\n\n")
            f.write("| Attribute | Balanced Acc | TPR | TNR |\n")
            f.write("|-----------|--------------|--------|--------|\n")
            if 'balanced_accuracy' in results and f'k={k}' in results['balanced_accuracy']:
                for attr in ATTRIBUTE_NAMES:
                    if attr in results['balanced_accuracy'][f'k={k}']['majority_vote']:
                        ba = results['balanced_accuracy'][f'k={k}']['majority_vote'][attr]
                        f.write(f"| {attr} | {ba['balanced_acc']:.4f} | {ba['tpr']:.4f} | {ba['tnr']:.4f} |\n")

        # Retrieval Precision@K
        f.write("\n## Retrieval Precision@K\n\n")
        f.write("Precision@K = (Top-K    ) / K\n\n")
        f.write("| Attribute |")
        for k in k_values:
            f.write(f" P@{k} |")
        f.write("\n")
        f.write("|-----------|" + "--------|" * len(k_values) + "\n")
        if 'precision_at_k' in results:
            for attr in ATTRIBUTE_NAMES:
                row = f"| {attr} |"
                for k in k_values:
                    if f'k={k}' in results['precision_at_k'] and attr in results['precision_at_k'][f'k={k}']:
                        prec = results['precision_at_k'][f'k={k}'][attr]['mean']
                        row += f" {prec:.4f} |"
                    else:
                        row += " N/A |"
                f.write(row + "\n")

        # Confusion Matrices
        f.write("\n## Confusion Matrices (Top-1, K=1)\n\n")
        for attr, cm in confusion_matrices.items():
            f.write(f"### {attr}\n\n")
            f.write("```\n")
            f.write(f"{cm}\n")
            f.write("```\n\n")
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                bal_acc = (tpr + tnr) / 2
                f.write(f"- TPR (Sensitivity): {tpr:.4f}\n")
                f.write(f"- TNR (Specificity): {tnr:.4f}\n")
                f.write(f"- FPR (False Positive Rate): {fpr:.4f}\n")
                f.write(f"- Balanced Accuracy: {bal_acc:.4f}\n\n")

    print(f"\nSaved metrics to {os.path.join(save_dir, 'eeg_to_report_metrics_v2g.md')}")

    # Visualize
    visualize_results(results, confusion_matrices, k_values, save_dir)


def save_detailed_examples(
    test_labels,
    test_sample_ids,
    test_reports,
    train_labels,
    train_sample_ids,
    train_reports,
    top_k_indices,
    save_dir,
    k=5
):
    """Save detailed retrieval examples"""

    def extract_subject_id(sample_id):
        parts = sample_id.split('_')
        return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else sample_id

    # Select diverse query subjects
    selected_query_indices = []
    selected_query_subjects = set()

    for i in range(len(test_labels)):
        query_subject = extract_subject_id(test_sample_ids[i])
        if query_subject not in selected_query_subjects:
            selected_query_indices.append(i)
            selected_query_subjects.add(query_subject)
            if len(selected_query_indices) >= 20:
                break

    with open(os.path.join(save_dir, 'retrieval_examples_v2g.txt'), 'w') as f:
        f.write("=== EEG-to-Report Retrieval Examples (Channel-Aware CLIP V2G) ===\n\n")

        for idx, i in enumerate(selected_query_indices, start=1):
            f.write(f"\n{'='*80}\n")
            f.write(f"Query #{i+1}: {test_sample_ids[i]}\n")
            f.write(f"{'='*80}\n\n")

            f.write("True Report:\n")
            f.write(f"{test_reports[i]}\n\n")

            f.write("True Labels:\n")
            for attr in ATTRIBUTE_NAMES:
                f.write(f"  {attr}: {test_labels[i].get(attr, 'N/A')}\n")

            f.write(f"\nTop-{k} Retrieved Reports:\n")

            selected_indices = [idx for idx in top_k_indices[i][:k] if idx >= 0]

            for rank, retrieved_idx in enumerate(selected_indices, start=1):
                retrieved_report = train_reports[retrieved_idx]
                retrieved_label = train_labels[retrieved_idx]

                matches = sum(
                    1 for attr in ATTRIBUTE_NAMES
                    if retrieved_label.get(attr, 0) == test_labels[i].get(attr, 0)
                )
                match_str = f"{matches}/{len(ATTRIBUTE_NAMES)} match"

                f.write(f"\n[Rank {rank}] ({match_str}) - {train_sample_ids[retrieved_idx]}\n")
                f.write(f"{retrieved_report}\n")

    print(f"Saved detailed examples to {os.path.join(save_dir, 'retrieval_examples_v2g.txt')}")


def visualize_results(results, confusion_matrices, k_values, save_dir):
    """Visualize evaluation results"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

    # 1. Per-Attribute Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    k_pos = np.arange(len(k_values))
    width = 0.12
    for i, attr in enumerate(ATTRIBUTE_NAMES):
        means = []
        for k in k_values:
            if f'{attr}_acc' in results[f'k={k}']:
                means.append(results[f'k={k}'][f'{attr}_acc']['mean'])
            else:
                means.append(0)
        ax1.bar(k_pos + i * width, means, width, label=attr)
    ax1.set_xlabel('K')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Per-Attribute Accuracy @ K')
    ax1.set_xticks(k_pos + width * 1.5)
    ax1.set_xticklabels([f'K={k}' for k in k_values])
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)

    # 2. Weighted Accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    means = []
    for k in k_values:
        if 'weighted_acc' in results[f'k={k}']:
            means.append(results[f'k={k}']['weighted_acc']['mean'])
        else:
            means.append(0)
    ax2.bar(range(len(k_values)), means, color='steelblue')
    ax2.set_xlabel('K')
    ax2.set_ylabel('Weighted Accuracy')
    ax2.set_title('Weighted Accuracy @ K')
    ax2.set_xticks(range(len(k_values)))
    ax2.set_xticklabels([f'K={k}' for k in k_values])
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)

    # 3. Match Quality
    ax3 = fig.add_subplot(gs[0, 2])
    k = k_values[-1]
    match_types = ['Exact\n(4/4)', 'Partial\n(>=3/4)', 'Partial\n(>=2/4)']
    match_values = [
        results[f'k={k}'].get('exact_match', {}).get('mean', 0),
        results[f'k={k}'].get('partial_match_3', {}).get('mean', 0),
        results[f'k={k}'].get('partial_match_2', {}).get('mean', 0),
    ]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    ax3.bar(match_types, match_values, color=colors)
    ax3.set_ylabel('Proportion')
    ax3.set_title(f'Match Quality @ K={k}')
    ax3.set_ylim(0, 1)
    ax3.grid(axis='y', alpha=0.3)

    # 4. MRR per Attribute
    ax4 = fig.add_subplot(gs[1, 0])
    mrr_means = []
    for attr in ATTRIBUTE_NAMES:
        if f'{attr}_mrr' in results.get('mrr', {}):
            mrr_means.append(results['mrr'][f'{attr}_mrr']['mean'])
        else:
            mrr_means.append(0)
    ax4.barh(ATTRIBUTE_NAMES, mrr_means, color='coral')
    ax4.set_xlabel('MRR')
    ax4.set_title('MRR per Attribute')
    ax4.grid(axis='x', alpha=0.3)
    ax4.set_xlim(0, 1)

    # 5. Pathological Success Rate
    ax5 = fig.add_subplot(gs[1, 1])
    success_rates = []
    for k in k_values:
        if 'pathological_success' in results[f'k={k}']:
            success_rates.append(results[f'k={k}']['pathological_success']['mean'])
        else:
            success_rates.append(0)
    ax5.plot(k_values, success_rates, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    ax5.set_xlabel('K')
    ax5.set_ylabel('Success Rate')
    ax5.set_title('Pathological Success @ K')
    ax5.set_ylim(0, 1)
    ax5.grid(alpha=0.3)

    # 6-9. Confusion Matrices
    for idx, attr in enumerate(ATTRIBUTE_NAMES):
        row = 2 if idx < 2 else 2
        col = idx % 3
        if idx >= 2:
            continue  # Only show first 2 in bottom row
        ax = fig.add_subplot(gs[2, col])

        if attr in confusion_matrices:
            cm = confusion_matrices[attr]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
            ax.set_title(f'{attr}\nConfusion Matrix (Top-1)', fontsize=10)
            ax.set_ylabel('True', fontsize=9)
            ax.set_xlabel('Predicted', fontsize=9)

    # Add remaining confusion matrices
    if len(ATTRIBUTE_NAMES) > 2:
        ax = fig.add_subplot(gs[2, 2])
        attr = ATTRIBUTE_NAMES[2]
        if attr in confusion_matrices:
            cm = confusion_matrices[attr]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
            ax.set_title(f'{attr}\nConfusion Matrix (Top-1)', fontsize=10)
            ax.set_ylabel('True', fontsize=9)
            ax.set_xlabel('Predicted', fontsize=9)

    fig.suptitle('EEG-to-Report Retrieval Performance (Channel-Aware CLIP V2G)', fontsize=14, fontweight='bold')

    plt.savefig(os.path.join(save_dir, 'eeg_to_report_metrics_v2g.png'), dpi=300, bbox_inches='tight')
    print(f"Saved figure to {os.path.join(save_dir, 'eeg_to_report_metrics_v2g.png')}")
    plt.close()


def collate_fn_separate(batch):
    """Collate function for separate encoding model.

    Input batch item: (eeg_patches, report, channel_infos, channel_names, sample_id)

    Returns:
        eeg_tensor: (B, C, P, patch_size)
        reports: List[str]
        channel_infos: List[List[str]]
        channel_names: List[List[str]]
        sample_ids: List[str]
    """
    num_channels = batch[0][0].shape[0]
    num_patches = batch[0][0].shape[1]
    patch_size = batch[0][0].shape[2]
    B = len(batch)

    eeg_array = np.zeros((B, num_channels, num_patches, patch_size), dtype=np.float32)
    for i, item in enumerate(batch):
        eeg_array[i] = item[0]

    eeg_tensor = torch.from_numpy(eeg_array)
    reports = [item[1] for item in batch]
    channel_infos = [item[2] for item in batch]
    channel_names = [item[3] for item in batch]
    sample_ids = [item[4] for item in batch]

    return eeg_tensor, reports, channel_infos, channel_names, sample_ids


def main():
    parser = argparse.ArgumentParser(description='EEG-to-Report Retrieval (Channel-Aware CLIP V2G)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to V2G model checkpoint')
    parser.add_argument('--data_dir', type=str, default=TUAB_PREPROCESSED_DIR,
                        help='Path to TUAB preprocessed data')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--k_values', type=int, nargs='+', default=[1, 5, 10],
                        help='K values for evaluation')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save results')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"\n=== Loading V2G Model ===")
    print(f"Checkpoint: {args.checkpoint}")

    model = CBraModCLIPChannelAwareSeparateV2G.load_from_checkpoint(args.checkpoint)
    model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    print(f"Model loaded successfully (V2G with Global Embedding)")
    print(f"  Per-channel dim: {model.per_channel_dim}")
    print(f"  Global dim: {model.global_dim}")

    # Load channel descriptions
    descriptions = get_cached_descriptions()

    # Load data
    print(f"\n=== Loading Data ===")
    print(f"Data directory: {args.data_dir}")

    # Train set (database)
    train_dataset = TUABPatchDatasetChannelAwareSeparate(
        data_dir=args.data_dir,
        split='train',
        mode='all',
        shuffle_files=False,
        channel_shuffle=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_separate,
        worker_init_fn=worker_init_fn,
    )

    # Test set (queries)
    test_dataset = TUABPatchDatasetChannelAwareSeparate(
        data_dir=args.data_dir,
        split='eval',
        shuffle_files=False,
        channel_shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_separate,
        worker_init_fn=worker_init_fn,
    )

    print(f"Train dataset loaded: {len(train_dataset)} samples (database)")
    print(f"Test dataset loaded: {len(test_dataset)} samples (queries)")

    # Extract embeddings
    train_report_embs, train_labels, train_reports, train_sample_ids = \
        extract_train_report_embeddings(model, train_loader, device, descriptions)

    test_eeg_embs, test_labels, test_sample_ids, test_reports = \
        extract_test_eeg_embeddings(model, test_loader, device)

    # Set save directory (default: ./eeg_to_report_results_v2g under current working directory)
    if args.save_dir is None:
        args.save_dir = os.path.join(os.getcwd(), 'eeg_to_report_results_v2g')

    # Perform retrieval and evaluation
    results, confusion_matrices = retrieve_and_evaluate(
        test_eeg_embs=test_eeg_embs,
        test_labels=test_labels,
        test_sample_ids=test_sample_ids,
        test_reports=test_reports,
        train_report_embs=train_report_embs,
        train_labels=train_labels,
        train_reports=train_reports,
        train_sample_ids=train_sample_ids,
        k_values=args.k_values,
        save_dir=args.save_dir,
    )

    print("\n=== Experiment Complete ===")
    print(f"Results saved to: {args.save_dir}")


if __name__ == '__main__':
    main()
