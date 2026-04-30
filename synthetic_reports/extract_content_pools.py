"""
Extract label-specific content pools from real TUH Abnormal EEG reports

This script analyzes real reports and extracts field contents separated by
their labels to ensure consistency when generating synthetic reports.
"""

import pandas as pd
import json
import re
from pathlib import Path
from collections import defaultdict


def extract_age_from_text(text):
    """Extract age from clinical history text"""
    if pd.isna(text):
        return None
    match = re.search(r'(\d+)\s*year old', str(text))
    return int(match.group(1)) if match else None


def extract_gender_from_text(text):
    """Extract gender from clinical history text"""
    if pd.isna(text):
        return None
    text_lower = str(text).lower()
    if 'female' in text_lower or 'woman' in text_lower:
        return 'female'
    elif 'male' in text_lower and 'female' not in text_lower:
        return 'male'
    return None


def has_epilepsy(row):
    """Determine if patient has epilepsy from report"""
    text = ' '.join([
        str(row.get('CLINICAL HISTORY', '')),
        str(row.get('IMPRESSION', '')),
        str(row.get('CLINICAL CORRELATION', ''))
    ]).lower()

    # Check for negative mentions
    if 'no epileptiform' in text or 'no epilepsy' in text:
        return False
    # Check for positive mentions
    if 'epilepsy' in text or 'epileptiform' in text:
        return True
    return None


def has_seizure(row):
    """Determine if patient has seizures from report"""
    clinical_history = str(row.get('CLINICAL HISTORY', '')).lower()

    if 'seizure-free' in clinical_history or 'no seizure' in clinical_history:
        return False
    if 'seizure' in clinical_history:
        return True
    return None


def has_medication(row):
    """Determine if patient has anti-epileptic medication"""
    meds = str(row.get('MEDICATIONS', '')).strip()

    if pd.isna(meds) or meds.lower() in ['none', 'none.', '', 'n/a']:
        return False

    # Check for common anti-epileptic drugs
    aed_keywords = ['keppra', 'dilantin', 'depakote', 'lamictal', 'trileptal',
                    'tegretol', 'phenytoin', 'valproic', 'levetiracetam']
    meds_lower = meds.lower()

    if any(aed in meds_lower for aed in aed_keywords):
        return True

    # If has other medications but not AEDs
    if len(meds) > 0:
        return False

    return None


def create_depression_pools():
    """
    Create template-based content pools for depression task.
    Since TUH doesn't have MDD diagnosis labels, we create pools with
    depression-specific clinical context for Mumtaz dataset zero-shot.
    """
    import random
    random.seed(42)

    # Depression-specific templates
    mdd_clinical_histories = [
        "Patient has a history of major depressive disorder. Patient reports persistent low mood and anhedonia.",
        "Diagnosed with MDD, currently on antidepressant medication. Patient referred for baseline recording.",
        "History of major depressive disorder currently under treatment. Patient reports fatigue and difficulty concentrating.",
        "Patient with established diagnosis of depression. Current symptoms include insomnia and low energy.",
        "MDD patient referred for EEG evaluation. Patient reports ongoing depressive symptoms despite treatment.",
        "Patient with recurrent major depressive disorder. Currently experiencing depressive episode.",
        "History of treatment-resistant depression. Patient referred for neurological evaluation.",
        "Patient diagnosed with major depression and anxiety disorder. Reports persistent sadness.",
        "MDD patient with comorbid anxiety. Currently on SSRI medication.",
        "Patient with chronic depression. Reports sleep disturbances and decreased appetite.",
    ]

    normal_clinical_histories = [
        "Patient referred for routine EEG evaluation. No history of depression or mood disorders.",
        "Patient referred for baseline recording. Mental health screening unremarkable.",
        "Routine EEG requested. Patient denies any symptoms of depression or anxiety.",
        "Patient presents for neurological evaluation. No psychiatric history reported.",
        "EEG requested for general assessment. Patient has no history of mood disorders.",
        "Healthy volunteer for research study. No psychiatric conditions reported.",
        "Patient referred for screening. No history of mental health conditions.",
        "Routine neurological assessment. Patient reports no mood disturbances.",
        "EEG evaluation requested. Patient has no significant psychiatric history.",
        "Patient referred for baseline assessment. No depression or anxiety reported.",
    ]

    # Antidepressant medications
    mdd_medications = [
        "Sertraline", "Fluoxetine", "Escitalopram", "Venlafaxine", "Bupropion",
        "Duloxetine", "Mirtazapine", "Paroxetine", "Citalopram", "Amitriptyline",
        "Sertraline, Trazodone", "Fluoxetine, Buspirone", "Escitalopram, Quetiapine",
        "Venlafaxine, Mirtazapine", "Bupropion, Sertraline"
    ]

    normal_medications = [
        "None reported", "None", "Aspirin", "Metformin", "Lisinopril",
        "Atorvastatin", "Omeprazole", "Levothyroxine", "Amlodipine", "Metoprolol"
    ]

    # Common fields (shared across both classes)
    introductions = [
        "Digital video EEG was performed using standard 10-20 electrode placement system. The patient was recorded during wakefulness and sleep.",
        "A 20-minute EEG was recorded using the standard 10-20 electrode placement system. Hyperventilation and photic stimulation were performed.",
        "Routine EEG was performed using standard 10-20 montage. Patient was recorded during wakefulness.",
    ]

    descriptions = [
        "In wakefulness, there is a well-organized posterior dominant rhythm of 10 Hz. Sleep stages including drowsiness and light sleep are captured with appropriate sleep architecture.",
        "The recording shows a 9.5 Hz alpha rhythm with normal anterior-posterior gradient. Sleep stages are captured with appropriate architecture.",
        "Background activity is characterized by a 10.2 Hz alpha rhythm in the posterior regions. Normal sleep architecture observed.",
        "The background EEG demonstrates normal organized activity with a well-defined posterior dominant rhythm of 9.8 Hz.",
        "In wakefulness, there is a posterior dominant rhythm of 9-10 Hz. Drowsiness and stage II sleep are captured.",
    ]

    impressions = [
        "Normal EEG in wakefulness and sleep.",
        "This is a normal EEG study.",
        "No epileptiform discharges or focal abnormalities.",
        "Normal awake and sleep EEG.",
        "EEG within normal limits for age.",
    ]

    correlations = [
        "No epileptiform features identified. Normal study for age and gender.",
        "This is a normal EEG study. Clinical correlation is recommended.",
        "No focal or epileptiform abnormalities noted.",
        "Normal EEG does not exclude underlying pathology. Clinical correlation recommended.",
    ]

    # Generate metadata
    mdd_metadata = []
    normal_metadata = []
    for _ in range(100):
        age = random.randint(20, 65)
        gender = random.choice(['male', 'female'])
        mdd_metadata.append({'age': age, 'gender': gender})
        normal_metadata.append({'age': age, 'gender': gender})

    pools = {
        'depression': {
            'mdd': {
                'metadata': mdd_metadata,
                'CLINICAL HISTORY': mdd_clinical_histories,
                'MEDICATIONS': mdd_medications,
                'INTRODUCTION': introductions,
                'DESCRIPTION OF THE RECORD': descriptions,
                'IMPRESSION': impressions,
                'CLINICAL CORRELATION': correlations,
            },
            'normal': {
                'metadata': normal_metadata,
                'CLINICAL HISTORY': normal_clinical_histories,
                'MEDICATIONS': normal_medications,
                'INTRODUCTION': introductions,
                'DESCRIPTION OF THE RECORD': descriptions,
                'IMPRESSION': impressions,
                'CLINICAL CORRELATION': correlations,
            }
        }
    }

    return pools


def extract_content_pools():
    """Extract label-specific content pools from real reports"""

    # Load reports
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from config import TUAB_REPORTS_CSV
        csv_path = TUAB_REPORTS_CSV
    except ImportError:
        csv_path = "data/TUAB_report.csv"
        
    df = pd.read_csv(csv_path)
    df = df[1:]  # Skip count row

    # Use only train set to avoid data leakage
    df = df[df['SET'] == 'train']

    print(f"Total reports: {len(df)} (train set only)")

    # Initialize content pools structure with metadata support
    def create_class_pool():
        pool = defaultdict(list)
        pool['metadata'] = []  # Store (pathological, age, gender) tuples
        return pool

    pools = {
        'pathological': {
            'normal': create_class_pool(),
            'abnormal': create_class_pool()
        },
        'gender': {
            'male': create_class_pool(),
            'female': create_class_pool()
        },
        'under_50': {
            'under_50': create_class_pool(),
            'over_50': create_class_pool()
        },
        'epilep': {
            'no_epilepsy': create_class_pool(),
            'epilepsy': create_class_pool()
        },
        'seizure': {
            'no_seizure': create_class_pool(),
            'seizure': create_class_pool()
        },
        'medication': {
            'no_medication': create_class_pool(),
            'medication': create_class_pool()
        }
    }

    # Fields to extract (50%+ coverage only)
    # Coverage: IMPRESSION 99.2%, DESCRIPTION 99.0%, CLINICAL HISTORY 98.4%,
    # MEDICATIONS 94.4%, INTRODUCTION 94.9%, CLINICAL CORRELATION 90.1%
    fields = ['IMPRESSION', 'DESCRIPTION OF THE RECORD', 'CLINICAL HISTORY',
              'MEDICATIONS', 'INTRODUCTION', 'CLINICAL CORRELATION']

    # Process each report
    for idx, row in df.iterrows():
        # Extract labels
        pathological_label = row.get('LABEL')
        age = extract_age_from_text(row.get('CLINICAL HISTORY'))
        gender = extract_gender_from_text(row.get('CLINICAL HISTORY'))
        epilep_label = has_epilepsy(row)
        seizure_label = has_seizure(row)
        medication_label = has_medication(row)

        # Add to pathological pools
        if pathological_label in ['normal', 'abnormal']:
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['pathological'][pathological_label][field].append(str(content).strip())
            # Add metadata (age, gender for this class)
            if age is not None and gender in ['male', 'female']:
                pools['pathological'][pathological_label]['metadata'].append({
                    'age': age,
                    'gender': gender
                })

        # Add to gender pools
        if gender in ['male', 'female']:
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['gender'][gender][field].append(str(content).strip())
            # Add metadata (pathological, age for this class)
            if pathological_label in ['normal', 'abnormal'] and age is not None:
                pools['gender'][gender]['metadata'].append({
                    'pathological': pathological_label,
                    'age': age
                })

        # Add to age pools
        if age is not None:
            age_category = 'under_50' if age < 50 else 'over_50'
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['under_50'][age_category][field].append(str(content).strip())
            # Add metadata (pathological, gender for this class)
            if pathological_label in ['normal', 'abnormal'] and gender in ['male', 'female']:
                pools['under_50'][age_category]['metadata'].append({
                    'pathological': pathological_label,
                    'gender': gender
                })

        # Add to epilepsy pools
        if epilep_label is not None:
            epilep_category = 'epilepsy' if epilep_label else 'no_epilepsy'
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['epilep'][epilep_category][field].append(str(content).strip())
            # Add metadata (pathological, age, gender for this class)
            if pathological_label in ['normal', 'abnormal'] and age is not None and gender in ['male', 'female']:
                pools['epilep'][epilep_category]['metadata'].append({
                    'pathological': pathological_label,
                    'age': age,
                    'gender': gender
                })

        # Add to seizure pools
        if seizure_label is not None:
            seizure_category = 'seizure' if seizure_label else 'no_seizure'
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['seizure'][seizure_category][field].append(str(content).strip())
            # Add metadata (pathological, age, gender for this class)
            if pathological_label in ['normal', 'abnormal'] and age is not None and gender in ['male', 'female']:
                pools['seizure'][seizure_category]['metadata'].append({
                    'pathological': pathological_label,
                    'age': age,
                    'gender': gender
                })

        # Add to medication pools
        if medication_label is not None:
            med_category = 'medication' if medication_label else 'no_medication'
            # Add field contents
            for field in fields:
                content = row.get(field)
                if pd.notna(content) and len(str(content).strip()) > 10:
                    pools['medication'][med_category][field].append(str(content).strip())
            # Add metadata (pathological, age, gender for this class)
            if pathological_label in ['normal', 'abnormal'] and age is not None and gender in ['male', 'female']:
                pools['medication'][med_category]['metadata'].append({
                    'pathological': pathological_label,
                    'age': age,
                    'gender': gender
                })

    # Remove duplicates (no size limit - use all train data)
    print("\n=== Content Pool Statistics ===")
    for task, classes in pools.items():
        print(f"\nTask: {task}")
        for class_name, field_dict in classes.items():
            print(f"  Class: {class_name}")
            for field, contents in field_dict.items():
                if field == 'metadata':
                    # For metadata, keep all (keep duplicates for realistic distribution)
                    print(f"    {field}: {len(contents)} entries")
                else:
                    # For text fields, remove duplicates but keep all unique entries
                    unique_contents = list(set(contents))
                    pools[task][class_name][field] = unique_contents
                    print(f"    {field}: {len(unique_contents)} unique entries")

    # Convert defaultdict to dict for JSON serialization
    pools_serializable = {}
    for task, classes in pools.items():
        pools_serializable[task] = {}
        for class_name, field_dict in classes.items():
            pools_serializable[task][class_name] = dict(field_dict)

    return pools_serializable


if __name__ == "__main__":
    print("Extracting label-specific content pools from real reports...")
    pools = extract_content_pools()

    # Add depression pools (template-based for Mumtaz dataset)
    print("\n=== Adding Depression Pools (template-based) ===")
    depression_pools = create_depression_pools()
    pools.update(depression_pools)
    print(f"  Added depression task with classes: {list(depression_pools['depression'].keys())}")

    # Save to JSON
    output_path = Path(__file__).parent / 'content_pools.json'
    with open(output_path, 'w') as f:
        json.dump(pools, f, indent=2)

    print(f"\n✓ Content pools saved to: {output_path}")
    print(f"  Total tasks: {len(pools)}")
    print(f"  Total size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
