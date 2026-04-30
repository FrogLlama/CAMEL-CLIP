# Utility functions

import os
import torch
import numpy as np
import random


def set_seed(seed=42):
    """
    Comprehensive seed setting for full reproducibility

    PyTorch Lightning seed_everything   
        .

    Args:
        seed (int):  (: 42)

    Note:
        - PyTorch Lightning seed_everything  
        - Python, NumPy, PyTorch    
        - CUDA  deterministic  
        -    hash randomization 
        - DataLoader worker    worker_init_fn 
    """
    try:
        from pytorch_lightning import seed_everything
        seed_everything(seed, workers=True)
        print(f"✅ PyTorch Lightning seed_everything({seed}) applied")
    except ImportError:
        print("⚠️  PyTorch Lightning not available, using manual seed setting")
        # Manual fallback
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # PyTorch 1.8+ deterministic algorithms
    try:
        torch.use_deterministic_algorithms(True)
    except (AttributeError, RuntimeError):
        pass

    print(f"✅ Full reproducibility mode enabled (seed={seed})")


def worker_init_fn(worker_id):
    """
    DataLoader worker  

     worker      
       

    Args:
        worker_id (int): DataLoader worker ID

    Usage:
        DataLoader(..., worker_init_fn=worker_init_fn)
    """
    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed)

    random.seed(worker_seed)


def to_tensor(array):
    """Convert Numpy array to Torch tensor"""
    return torch.from_numpy(array).float()


def generate_mask(bz, ch_num, patch_num, mask_ratio, device):
    """
       ( masking )

    Args:
        bz: batch size
        ch_num: number of channels
        patch_num: number of patches
        mask_ratio: masking ratio (0-1)
        device: torch device

    Returns:
        mask: (bz, ch_num, patch_num) binary mask
    """
    mask = torch.zeros((bz, ch_num, patch_num), dtype=torch.long, device=device)
    mask = mask.bernoulli_(mask_ratio)
    return mask


def split_tuab_subjects(all_files, split_ratio, split_seed, stratified):
    """
    TUAB dataset subject-level stratified train/val split

    Subject-level split     
    train  val     .

    Args:
        all_files:    
        split_ratio: Train  (e.g., 0.9 for 90% train, 10% val)
        split_seed: Random seed for reproducibility
        stratified: pathological status stratify 

    Returns:
        train_files: Training   
        val_files: Validation   
    """
    from collections import defaultdict
    import pickle

    subject_to_files = defaultdict(list)
    subject_to_pathological = {}

    print(f"\nProcessing {len(all_files)} files for subject-level split...")

    for file_path in all_files:
        # Extract subject ID from filename
        # Format: {subject}_{session}_{token}_{window}.pkl
        filename = os.path.basename(file_path)
        subject_id = filename.split('_')[0]
        subject_to_files[subject_id].append(file_path)

        # Extract pathological status (only need once per subject)
        if subject_id not in subject_to_pathological:
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                    report = data['report']

                # Parse pathological status from report
                # Format: "age: 39, gender: M, pathological: True, ..."
                pathological = None
                for part in report.split(','):
                    part_lower = part.lower().strip()
                    if part_lower.startswith('pathological:'):
                        value = part.split(':')[1].strip().lower()
                        pathological = (value == 'true')
                        break

                subject_to_pathological[subject_id] = pathological
            except Exception as e:
                print(f"Warning: Could not parse pathological status for {filename}: {e}")
                subject_to_pathological[subject_id] = None

    subjects = list(subject_to_files.keys())
    n_subjects = len(subjects)

    print(f"\nSubject-level split summary:")
    print(f"  Total subjects: {n_subjects}")
    print(f"  Total samples: {len(all_files)}")

    # 2. Stratified or simple split
    if stratified:
        # Group subjects by pathological status
        normal_subjects = [s for s in subjects if subject_to_pathological.get(s) == False]
        abnormal_subjects = [s for s in subjects if subject_to_pathological.get(s) == True]
        unknown_subjects = [s for s in subjects if subject_to_pathological.get(s) is None]

        print(f"  Normal subjects: {len(normal_subjects)}")
        print(f"  Abnormal subjects: {len(abnormal_subjects)}")
        if unknown_subjects:
            print(f"  Unknown subjects: {len(unknown_subjects)}")

        # Set random seed
        rng = np.random.RandomState(split_seed)

        # Shuffle each group separately
        rng.shuffle(normal_subjects)
        rng.shuffle(abnormal_subjects)
        rng.shuffle(unknown_subjects)

        # Split each group by ratio
        n_train_normal = int(len(normal_subjects) * split_ratio)
        n_train_abnormal = int(len(abnormal_subjects) * split_ratio)
        n_train_unknown = int(len(unknown_subjects) * split_ratio)

        train_subjects = (
            normal_subjects[:n_train_normal] +
            abnormal_subjects[:n_train_abnormal] +
            unknown_subjects[:n_train_unknown]
        )

        val_subjects = (
            normal_subjects[n_train_normal:] +
            abnormal_subjects[n_train_abnormal:] +
            unknown_subjects[n_train_unknown:]
        )
    else:
        # Simple random split without stratification
        rng = np.random.RandomState(split_seed)
        subjects_shuffled = subjects.copy()
        rng.shuffle(subjects_shuffled)

        n_train = int(n_subjects * split_ratio)
        train_subjects = subjects_shuffled[:n_train]
        val_subjects = subjects_shuffled[n_train:]

    # 3. Gather files for each split
    train_files = []
    val_files = []

    for subject in train_subjects:
        train_files.extend(subject_to_files[subject])

    for subject in val_subjects:
        val_files.extend(subject_to_files[subject])

    # 4. Verify no subject overlap
    train_subject_set = set(train_subjects)
    val_subject_set = set(val_subjects)
    overlap = train_subject_set & val_subject_set

    if overlap:
        raise RuntimeError(f"Subject overlap detected: {overlap}")

    print(f"\n  Split results:")
    print(f"    Train: {len(train_subjects)} subjects ({len(train_subjects)/n_subjects*100:.1f}%), {len(train_files)} samples")
    print(f"    Val: {len(val_subjects)} subjects ({len(val_subjects)/n_subjects*100:.1f}%), {len(val_files)} samples")
    print(f"  ✅ No subject overlap verified")
    print(f"  Split seed: {split_seed}")

    return train_files, val_files


def extract_labels_from_texts(text_batch):
    """
    Extract labels from report texts for 4 tasks
    Used by both logistic regression and zero-shot evaluation

    Args:
        text_batch: list of report strings

    Returns:
        labels: (B, 4) tensor [pathological, gender, under_50, medication]
    """
    import re

    B = len(text_batch)
    labels = torch.zeros(B, 4, dtype=torch.long)

    for i, text in enumerate(text_batch):
        # Task 0: pathological (abnormal=1, normal=0)
        pathological_match = re.search(r'pathological:\s*(\w+)', text)
        if pathological_match and pathological_match.group(1) == 'True':
            labels[i, 0] = 1  # abnormal

        # Task 1: gender (F=1, M=0)
        gender_match = re.search(r'gender:\s*([MFX])', text)
        if gender_match and gender_match.group(1) == 'F':
            labels[i, 1] = 1

        # Task 2: under_50 (<50=1, >=50=0)
        age_match = re.search(r'age:\s*(\d+)', text)
        if age_match:
            age = int(age_match.group(1))
            if age < 50:
                labels[i, 2] = 1

        # Task 3: medication (has meds=1, no meds=0)
        # Following EEGClip implementation
        medication_list = ["keppra", "dilantin", "depakote"]
        text_lower = text.lower()
        if any(med in text_lower for med in medication_list):
            labels[i, 3] = 1

    return labels


def evaluate_zeroshot_validation(model, eeg_embeddings, text_batch, device, n_reports=100):
    """
    Zero-shot evaluation for validation using synthetic reports

    Args:
        model: CBraModCLIP instance
        eeg_embeddings: (N, D) tensor of EEG embeddings
        text_batch: list of N report strings (for label extraction)
        device: torch device
        n_reports: number of synthetic reports to use per class

    Returns:
        dict: {'pathological': acc, 'gender': acc, 'under_50': acc, 'medication': acc}
    """
    import re
    from scipy.spatial import distance
    from sklearn.metrics import balanced_accuracy_score

    try:
        from synthetic_reports.load_synthetic_reports import load_synthetic_reports
    except ImportError:
        print("Warning: Cannot import synthetic_reports.load_synthetic_reports")
        return {}

    model.eval()
    eeg_embeddings_np = eeg_embeddings.cpu().numpy()

    # Task configurations (only 4 tasks)
    TASK_CONFIGS = {
        'pathological': {
            'class_names': ['normal', 'abnormal'],
        },
        'gender': {
            'class_names': ['male', 'female'],
        },
        'under_50': {
            'class_names': ['over_50', 'under_50'],
        },
        'medication': {
            'class_names': ['no_medication', 'medication'],
        },
    }

    results = {}

    for task_name, task_config in TASK_CONFIGS.items():
        class_names = task_config['class_names']

        # Extract text prototypes from synthetic reports
        text_embeddings_list = []

        for class_name in class_names:
            try:
                # Load synthetic reports
                reports = load_synthetic_reports(task_name, class_name)
                reports = reports[:n_reports]  # Limit to n_reports

                # Extract embeddings for all reports
                embeddings = []
                batch_size = 32

                with torch.no_grad():
                    for j in range(0, len(reports), batch_size):
                        batch_reports = reports[j:j+batch_size]

                        # Get text embeddings
                        text_emb = model.text_encoder(batch_reports)  # (B, 768)
                        emb = model.text_projection(text_emb)  # (B, proj_dim)

                        # Normalize if model uses normalization
                        if model.normalize:
                            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)

                        embeddings.append(emb.cpu().numpy())

                # Concatenate and compute mean as prototype
                all_embeddings = np.concatenate(embeddings, axis=0)  # (n_reports, D)
                prototype = np.mean(all_embeddings, axis=0)  # (D,)

                # Normalize
                prototype = prototype / (np.linalg.norm(prototype) + 1e-8)

                text_embeddings_list.append(prototype)

            except Exception as e:
                print(f"⚠️  Warning: Failed to load synthetic reports for {task_name}/{class_name}: {e}")
                # Skip this task if we can't load synthetic reports
                break

        # Skip if we couldn't load both classes
        if len(text_embeddings_list) != 2:
            continue

        # text_embeddings: (2, D)
        text_embeddings = np.array(text_embeddings_list)

        # Extract ground truth labels for this task
        labels = []
        for text in text_batch:
            if task_name == "pathological":
                pathological_match = re.search(r'pathological:\s*(\w+)', text)
                if pathological_match and pathological_match.group(1) == 'True':
                    labels.append(1)  # abnormal
                else:
                    labels.append(0)  # normal

            elif task_name == "gender":
                gender_match = re.search(r'gender:\s*([MFX])', text)
                if gender_match and gender_match.group(1) == 'F':
                    labels.append(1)
                else:
                    labels.append(0)  # M or X -> 0

            elif task_name == "under_50":
                age_match = re.search(r'age:\s*(\d+)', text)
                if age_match:
                    age = int(age_match.group(1))
                    labels.append(1 if age < 50 else 0)
                else:
                    labels.append(0)  # default to over 50

            elif task_name == "medication":
                medication_list = ["keppra", "dilantin", "depakote"]
                text_lower = text.lower()
                labels.append(1 if any(med in text_lower for med in medication_list) else 0)

        labels = np.array(labels)

        # Check if we have at least 2 classes
        if len(np.unique(labels)) < 2:
            print(f"⚠️  Skipping {task_name}: only {len(np.unique(labels))} classes in validation")
            continue

        # Classify using cosine distance
        predictions = []
        for eeg_emb in eeg_embeddings_np:
            d0 = distance.cosine(eeg_emb, text_embeddings[0])  # class 0
            d1 = distance.cosine(eeg_emb, text_embeddings[1])  # class 1
            predictions.append(0 if d0 < d1 else 1)

        predictions = np.array(predictions)

        # Compute balanced accuracy
        balanced_acc = balanced_accuracy_score(labels, predictions)

        results[task_name] = balanced_acc

    return results
