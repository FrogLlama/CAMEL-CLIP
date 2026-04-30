"""
Generate synthetic reports with label-specific content pools

This script generates diverse synthetic reports by combining field contents
from the same label category to ensure consistency within each report.
"""

import json
import random
from pathlib import Path
from collections import defaultdict


# All fields to include in synthetic reports (matching actual training data)
ALL_FIELDS = ['CLINICAL HISTORY', 'MEDICATIONS', 'INTRODUCTION',
              'DESCRIPTION OF THE RECORD', 'IMPRESSION', 'CLINICAL CORRELATION']


# Consistency validation rules
CONSISTENCY_RULES = {
    'pathological': {
        'normal': {
            'forbidden_keywords': ['abnormal eeg', 'markedly abnormal', 'epileptiform discharge',
                                   'focal slowing', 'background slowing', 'sharp wave', 'spike']
        },
        'abnormal': {
            'forbidden_keywords': ['normal eeg', 'eeg within normal limits', 'no epileptiform']
        }
    },
    'epilep': {
        'no_epilepsy': {
            'forbidden_keywords': ['epileptiform discharge', 'sharp wave', 'spike and wave',
                                   'has epilepsy', 'with epilepsy']
        },
        'epilepsy': {
            'forbidden_keywords': ['no epileptiform', 'seizure-free']
        }
    },
    'seizure': {
        'no_seizure': {
            'forbidden_keywords': ['with seizure', 'recurrent seizure']
        },
        'seizure': {
            'forbidden_keywords': ['seizure-free', 'no seizure']
        }
    }
}


def validate_report_consistency(report_text, task_name, class_name):
    """Validate report doesn't contain contradictory information"""
    rules = CONSISTENCY_RULES.get(task_name, {}).get(class_name, {})
    if not rules:
        return True, "No rules defined"

    report_lower = report_text.lower()

    # Check forbidden keywords
    for keyword in rules.get('forbidden_keywords', []):
        if keyword in report_lower:
            return False, f"Found forbidden keyword: '{keyword}'"

    return True, "OK"


def format_report(field_contents, metadata=None):
    """Format report fields into readable text with optional metadata

    Args:
        field_contents: Dictionary of field contents
        metadata: Optional dict with 'pathological', 'age', 'gender' keys

    Returns:
        Formatted report string matching training data format
    """
    # Field order matching actual TUH reports (tuh_description.csv format)
    field_order = ['CLINICAL HISTORY', 'MEDICATIONS', 'INTRODUCTION',
                   'DESCRIPTION OF THE RECORD', 'IMPRESSION', 'CLINICAL CORRELATION']

    field_parts = []
    for field in field_order:
        if field in field_contents and field_contents[field]:
            field_parts.append(f"{field}: {field_contents[field]}")

    report_body = '\n'.join(field_parts)

    # Add metadata prefix if provided (matching train_eegclip_tuh_v3.py format)
    # Format: "pathological: normal, age: 53, gender: F, CLINICAL HISTORY: ..."
    if metadata:
        metadata_parts = []
        if 'pathological' in metadata:
            metadata_parts.append(f"pathological: {metadata['pathological']}")
        if 'age' in metadata:
            metadata_parts.append(f"age: {metadata['age']}")
        if 'gender' in metadata:
            metadata_parts.append(f"gender: {metadata['gender']}")

        if metadata_parts:
            metadata_str = ", ".join(metadata_parts)
            return f"{metadata_str}, {report_body}"

    return report_body


def generate_synthetic_report(task_name, class_name, content_pools, report_id,
                             add_metadata=True):
    """
    Generate a single synthetic report with consistent content

    Args:
        task_name: Name of the task (e.g., 'pathological')
        class_name: Class label (e.g., 'normal', 'abnormal')
        content_pools: Dictionary of label-specific content pools
        report_id: Unique ID for this report
        add_metadata: Whether to add metadata prefix (pathological, age, gender)

    Returns:
        Tuple of (report_text, is_valid)
    """
    random.seed(report_id)  # For reproducibility

    class_pool = content_pools[task_name][class_name]

    # Select content for all fields (all fields are treated equally)
    field_contents = {}
    for field in ALL_FIELDS:
        if field in class_pool and len(class_pool[field]) > 0:
            field_contents[field] = random.choice(class_pool[field])

    # Extract metadata from content pools (realistic distribution)
    metadata = None
    if add_metadata and 'metadata' in class_pool and len(class_pool['metadata']) > 0:
        # Randomly select metadata from this class's actual metadata pool
        metadata_sample = random.choice(class_pool['metadata'])

        # Build metadata dict - fill in missing keys based on task
        metadata = {}

        # Get pathological from metadata or infer from task
        if 'pathological' in metadata_sample:
            metadata['pathological'] = metadata_sample['pathological']
        elif task_name == 'pathological':
            metadata['pathological'] = class_name
        else:
            metadata['pathological'] = random.choice(['normal', 'abnormal'])

        # Get age from metadata or infer from task
        if 'age' in metadata_sample:
            metadata['age'] = metadata_sample['age']
        elif task_name == 'under_50':
            metadata['age'] = random.randint(20, 49) if class_name == 'under_50' else random.randint(50, 85)
        else:
            metadata['age'] = random.randint(20, 85)

        # Get gender from metadata or infer from task
        if 'gender' in metadata_sample:
            metadata['gender'] = 'M' if metadata_sample['gender'] == 'male' else 'F'
        elif task_name == 'gender':
            metadata['gender'] = 'M' if class_name == 'male' else 'F'
        else:
            metadata['gender'] = random.choice(['M', 'F'])

    # Format report with metadata
    report_text = format_report(field_contents, metadata)

    # Validate consistency
    is_valid, msg = validate_report_consistency(report_text, task_name, class_name)

    if not is_valid:
        # Try again with different random selection
        return generate_synthetic_report(task_name, class_name, content_pools,
                                        report_id + 10000, add_metadata)

    return report_text, is_valid


def generate_reports_for_task_class(task_name, class_name, content_pools, n_reports=100):
    """Generate multiple synthetic reports for a task-class pair"""
    reports = []
    failed_count = 0
    attempts = 0
    max_attempts = n_reports * 3

    print(f"  Generating {n_reports} reports for {task_name}/{class_name}...")

    while len(reports) < n_reports and attempts < max_attempts:
        report_text, is_valid = generate_synthetic_report(
            task_name, class_name, content_pools, attempts
        )

        if is_valid:
            reports.append(report_text)
        else:
            failed_count += 1

        attempts += 1

    if len(reports) < n_reports:
        print(f"    Warning: Only generated {len(reports)}/{n_reports} reports "
              f"({failed_count} failed validation)")
    else:
        print(f"    ✓ Generated {len(reports)} reports ({failed_count} failed validation)")

    return reports


def save_reports(reports, task_name, class_name, output_dir):
    """Save generated reports to file"""
    output_path = output_dir / f"{task_name}_{class_name}_reports.txt"

    with open(output_path, 'w') as f:
        # Use separator between reports
        separator = "\n\n" + "="*80 + "\n\n"
        f.write(separator.join(reports))

    print(f"    Saved to: {output_path.name}")


def generate_all_synthetic_reports(n_reports_per_class=100):
    """Generate synthetic reports for all tasks and classes"""

    # Load content pools
    pools_path = Path(__file__).parent / 'content_pools.json'
    with open(pools_path, 'r') as f:
        content_pools = json.load(f)

    output_dir = Path(__file__).parent / 'generated'
    output_dir.mkdir(exist_ok=True)

    # Task to class name mapping
    task_classes = {
        'pathological': ['normal', 'abnormal'],
        'gender': ['male', 'female'],
        'under_50': ['under_50', 'over_50'],
        'epilep': ['no_epilepsy', 'epilepsy'],
        'seizure': ['no_seizure', 'seizure'],
        'medication': ['no_medication', 'medication'],
        # Downstream dataset tasks
        'depression': ['normal', 'mdd'],
    }

    print("\n=== Generating Synthetic Reports ===\n")

    statistics = defaultdict(dict)

    for task_name, class_names in task_classes.items():
        print(f"Task: {task_name}")

        for class_name in class_names:
            # Generate reports
            reports = generate_reports_for_task_class(
                task_name, class_name, content_pools, n_reports_per_class
            )

            # Save reports
            save_reports(reports, task_name, class_name, output_dir)

            # Store statistics
            statistics[task_name][class_name] = len(reports)

        print()

    # Print summary
    print("\n=== Summary ===")
    total_reports = 0
    for task_name, classes in statistics.items():
        task_total = sum(classes.values())
        total_reports += task_total
        print(f"{task_name}: {task_total} reports")
        for class_name, count in classes.items():
            print(f"  - {class_name}: {count}")

    print(f"\nTotal synthetic reports generated: {total_reports}")

    return statistics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Generate synthetic EEG reports')
    parser.add_argument('--n_reports', type=int, default=100,
                        help='Number of reports to generate per class (default: 100)')
    args = parser.parse_args()

    statistics = generate_all_synthetic_reports(n_reports_per_class=args.n_reports)

    print("\n✓ Synthetic report generation complete!")
