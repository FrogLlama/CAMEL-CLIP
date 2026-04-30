# TUAB Data Preprocessing Script
# Role: Read TUAB v3.0.1 EDF files, convert to patches (21, 6, 200), and save as pickle
# Uses only MNE, implemented without Braindecode

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import pickle
import argparse
from tqdm import tqdm

import numpy as np
import pandas as pd
import mne

from config import *

mne.set_log_level("ERROR")


def parse_edf_header(edf_file):
    """
    Parse age and gender from EDF header (EEGClip style)

    Returns:
        age: int (default 50 if not found)
        gender: str ('M', 'F', or 'X' if not found)
    """
    try:
        with open(edf_file, 'rb') as f:
            header = f.read(80).decode('ascii', errors='ignore').strip()
            parts = header.split()

            gender = 'X'
            age = 50

            for part in parts:
                if part in ['F', 'M']:
                    gender = part
                    break

            for part in parts:
                if part.startswith('Age:'):
                    try:
                        age = int(part.replace('Age:', ''))
                        break
                    except:
                        pass

            return age, gender
    except:
        return 50, 'X'


def load_csvs():
    """   CSV """
    print("Loading CSV files...")
    mapping_df = pd.read_csv(TUAB_MAPPING_CSV)
    reports_df = pd.read_csv(TUAB_REPORTS_CSV)
    print(f"  Mapping: {len(mapping_df)} entries")
    print(f"  Reports: {len(reports_df)} entries")
    return mapping_df, reports_df


def get_report_for_edf(edf_path, mapping_df, reports_df):
    """
    EDF      
    EEGClip : v3 filename → v2 path → subject (8 ) → report 
     available clinical report   + age, gender 

    Returns:
        report_string: str or None
        metadata: dict or None
        error_type: str or None
    """
    base_name = os.path.basename(edf_path)

    mapping = mapping_df[mapping_df['path_new'].str.contains(base_name, na=False)]
    if len(mapping) == 0:
        return None, None, 'mapping_not_found'

    v2_path = mapping.iloc[0]['path']
    pathological_code = mapping.iloc[0]['pathological']  # 0 or 1
    # EEGClip uses True/False (as strings)
    pathological_value = 'True' if pathological_code == 1 else 'False'

    path_parts = v2_path.split('/')
    v2_subject = None
    for part in path_parts:
        if part.isdigit() and len(part) == 8:
            v2_subject = part
            break

    if v2_subject is None:
        return None, None, 'report_not_found'

    report_data = reports_df[reports_df['SUBJECT'] == int(v2_subject)]

    if len(report_data) == 0:
        return None, None, 'report_not_found'

    report_row = report_data.iloc[0]

    age, gender = parse_edf_header(edf_path)

    # Exactly matching: ['age', 'gender', 'pathological', 'IMPRESSION', ...]
    report_parts = []

    # Add metadata FIRST (EEGClip exact order: age, gender, pathological)
    report_parts.append(f"age: {age}")
    report_parts.append(f"gender: {gender}")
    report_parts.append(f"pathological: {pathological_value}")  # True/False, not normal/abnormal

    # Add all available clinical report fields (EEGClip exact order)
    text_categories = [
        'IMPRESSION', 'DESCRIPTION OF THE RECORD',
        'CLINICAL HISTORY', 'MEDICATIONS', 'INTRODUCTION',
        'CLINICAL CORRELATION', 'HEART RATE', 'FINDINGS', 'REASON FOR STUDY',
        'TECHNICAL DIFFICULTIES', 'EVENTS', 'CONDITION OF THE RECORDING',
        'PAST MEDICAL HISTORY', 'TYPE OF STUDY', 'ACTIVATION PROCEDURES'
        # NOTE: CBraMod CSV doesn't have 'NOTE' field, but it's 0.0% used in EEGClip anyway
    ]

    for category in text_categories:
        value = report_row.get(category, '')
        if value and not pd.isna(value) and len(str(value).strip()) > 0:
            report_parts.append(f"{category}: {str(value).strip()}")

    # Join with ", " separator (EEGClip style)
    report_string = ", ".join(report_parts) + ", "

    metadata = {
        'pathological': pathological_value,  # True/False
        'age': age,
        'gender': gender,
        'subject': v2_subject,
    }

    return report_string, metadata, None


def preprocess_edf(edf_path, mapping_df, reports_df):
    """
    EDF      
    MNE  (Braindecode WindowsDataset  )

    Returns:
        windows_list: list of (eeg_patches, window_idx) tuples or None
        report: str or None
        base_sample_id: str or None
        error_type: str or None
    """
    report, metadata, error = get_report_for_edf(edf_path, mapping_df, reports_df)
    if report is None:
        return None, None, None, error

    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')

        available_channels = [ch for ch in TUAB_CHANNELS if ch in raw.ch_names]
        if len(available_channels) < TUAB_N_CHANS:
            return None, None, None, 'insufficient_channels'

        raw.pick_channels(available_channels[:TUAB_N_CHANS])

        if raw.times[-1] < TUAB_STOP_OFFSET_SEC:
            return None, None, None, 'insufficient_duration'
        raw.crop(tmin=TUAB_START_OFFSET_SEC, tmax=TUAB_STOP_OFFSET_SEC)

        # Step 5: Resample
        if raw.info['sfreq'] != TUAB_SFREQ:
            raw.resample(TUAB_SFREQ, verbose='ERROR')

        # Step 6: Average reference
        raw.set_eeg_reference('average', verbose='ERROR')

        data = raw.get_data()  # (21, ~12000 samples)

        data = data * 1e6  # to microvolts
        data = np.clip(data, -800, 800)
        data = data / 30.0

        windows_list = []
        window_idx = 0
        start = 0

        while start + TUAB_WINDOW_SIZE_SAMPLES <= data.shape[1]:
            # Extract window
            window_data = data[:, start:start + TUAB_WINDOW_SIZE_SAMPLES]

            # Reshape to patches (21, 1200) → (21, 6, 200)
            eeg_patches = window_data.reshape(TUAB_N_CHANS, TUAB_NUM_PATCHES, TUAB_PATCH_SIZE)

            windows_list.append((eeg_patches.astype(np.float32), window_idx))

            start += TUAB_WINDOW_STRIDE_SAMPLES
            window_idx += 1

        # Base sample ID
        base_sample_id = os.path.basename(edf_path).replace('.edf', '')

        if len(windows_list) == 0:
            return None, None, None, 'no_windows_created'

        return windows_list, report, base_sample_id, None

    except Exception as e:
        return None, None, None, f'processing_error: {str(e)}'


def main():
    parser = argparse.ArgumentParser(description='Preprocess TUAB to patches')
    parser.add_argument('--splits', nargs='+', default=['train', 'eval'],
                        help='Splits to process (train, eval)')
    args = parser.parse_args()

    setup_directories()

    mapping_df, reports_df = load_csvs()

    total_stats = {
        'total_files': 0,
        'total_windows': 0,
        'mapping_not_found': 0,
        'report_not_found': 0,
        'insufficient_channels': 0,
        'insufficient_duration': 0,
        'processing_error': 0,
        'no_windows_created': 0,
        'success_files': 0,
    }

    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"Processing {split} split")
        print(f"{'='*60}")

        split_dir = os.path.join(TUAB_RAW_DIR, split)
        edf_files = glob.glob(os.path.join(split_dir, '**', '*.edf'), recursive=True)

        print(f"Found {len(edf_files)} EDF files")

        stats = {key: 0 for key in total_stats.keys()}
        stats['total_files'] = len(edf_files)

        for edf_path in tqdm(edf_files, desc=f"Processing {split}"):
            windows_list, report, base_sample_id, error = preprocess_edf(
                edf_path, mapping_df, reports_df
            )

            if windows_list is None:
                if error and error in stats:
                    stats[error] += 1
                elif error and error.startswith('processing_error'):
                    stats['processing_error'] += 1
                continue

            for eeg_patches, window_idx in windows_list:
                sample_id = f"{base_sample_id}_w{window_idx:02d}"
                output_path = os.path.join(TUAB_PREPROCESSED_DIR, split, f"{sample_id}.pkl")

                with open(output_path, 'wb') as f:
                    pickle.dump({
                        'eeg_patches': eeg_patches,
                        'report': report,
                        'sample_id': sample_id,
                    }, f)

                stats['total_windows'] += 1

            stats['success_files'] += 1

        print(f"\n{split} Statistics:")
        print(f"  Total EDF files: {stats['total_files']}")
        print(f"  Success files: {stats['success_files']} ({stats['success_files']/stats['total_files']*100:.1f}%)")
        print(f"  Total windows created: {stats['total_windows']}")
        print(f"  Avg windows per file: {stats['total_windows']/max(stats['success_files'], 1):.1f}")
        print(f"  Failures:")
        print(f"    Mapping not found: {stats['mapping_not_found']}")
        print(f"    Report not found: {stats['report_not_found']}")
        print(f"    Insufficient channels: {stats['insufficient_channels']}")
        print(f"    Insufficient duration: {stats['insufficient_duration']}")
        print(f"    No windows created: {stats['no_windows_created']}")
        print(f"    Processing errors: {stats['processing_error']}")

        for key in total_stats:
            total_stats[key] += stats[key]

    print(f"\n{'='*60}")
    print("Overall Statistics:")
    print(f"  Total EDF files: {total_stats['total_files']}")
    print(f"  Success files: {total_stats['success_files']} ({total_stats['success_files']/max(total_stats['total_files'],1)*100:.1f}%)")
    print(f"  Total windows created: {total_stats['total_windows']}")
    print(f"  Avg windows per file: {total_stats['total_windows']/max(total_stats['success_files'], 1):.1f}")
    print(f"  Total failures: {total_stats['total_files'] - total_stats['success_files']}")
    print(f"{'='*60}")
    print(f"\n✅ Preprocessing complete!")
    print(f"Output: {TUAB_PREPROCESSED_DIR}")


if __name__ == "__main__":
    main()
