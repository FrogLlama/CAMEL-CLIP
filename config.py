# CAMEL-CLIP Project Configuration File
# Role: Manage relative paths and default training/evaluation values

import os

# ========================
# Project Root
# ========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data_root")

# ========================
# Data Paths
# ========================

# TUAB (Raw)
TUAB_RAW_DIR = os.path.join(DATA_ROOT, "tuab", "edf")
TUAB_MAPPING_CSV = os.path.join(PROJECT_ROOT, "data", "TUAB_mapping.csv")
TUAB_REPORTS_CSV = os.path.join(PROJECT_ROOT, "data", "TUAB_report.csv")

# TUAB (Preprocessed)
TUAB_PREPROCESSED_DIR = os.path.join(DATA_ROOT, "tuab_preprocessed")

# CHB-MIT
CHBMIT_DATA_DIR = os.path.join(DATA_ROOT, "chbmit")

# Mumtaz 2016
MUMTAZ_RAW_DIR = os.path.join(DATA_ROOT, "mumtaz", "raw")
MUMTAZ_LMDB_PATH = os.path.join(DATA_ROOT, "mumtaz", "lmdb")

# ========================
# Model Paths
# ========================

# ClinicalBERT
CLINICALBERT_MODEL = "medicalai/ClinicalBERT"
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "checkpoint.ckpt")

# Result Storage
RESULTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")

# ========================
# TUAB EEG Parameters
# ========================

TUAB_CHANNELS = [
    "EEG A1-REF", "EEG A2-REF", "EEG FP1-REF", "EEG FP2-REF",
    "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
    "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF",
    "EEG F7-REF", "EEG F8-REF", "EEG T3-REF", "EEG T4-REF",
    "EEG T5-REF", "EEG T6-REF", "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF"
]
TUAB_SFREQ = 100  # Hz (after resampling)
TUAB_N_CHANS = 21
TUAB_NUM_PATCHES = 6
TUAB_PATCH_SIZE = 200
TUAB_INPUT_SAMPLES = 1200  # 6 * 200 = 12 seconds

# Sliding window parameters
TUAB_WINDOW_SIZE_SAMPLES = 1200  # 12-second window
TUAB_WINDOW_STRIDE_SAMPLES = 519  # 5.19-second stride (~43% overlap)
TUAB_START_OFFSET_SEC = 60  # Start from 60 seconds
TUAB_STOP_OFFSET_SEC = 180  # End at 180 seconds

# Train/Val Split
TUAB_SPLIT_RATIO = 0.9  # 90% train, 10% validation
TUAB_SPLIT_SEED = 42
TUAB_STRATIFIED_SPLIT = True

# ========================
# CHB-MIT EEG Parameters
# ========================

# CHB-MIT 16 channels (10-20 system based, bipolar montage)
# Left temporal -> Right temporal -> Left parasagittal -> Right parasagittal
CHBMIT_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",    # Left temporal chain
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",    # Right temporal chain
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",    # Left parasagittal chain
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",    # Right parasagittal chain
]
CHBMIT_N_CHANS = 16
CHBMIT_NUM_PATCHES = 10
CHBMIT_PATCH_SIZE = 200
CHBMIT_INPUT_SAMPLES = 2000  # 10 * 200

# ========================
# Mumtaz EEG Parameters
# ========================

# Mumtaz 19 channels (10-20 system, Linked Ear reference)
MUMTAZ_CHANNELS = [
    "FP1-LE", "FP2-LE",     # Frontal pole
    "F3-LE", "F4-LE",       # Frontal
    "C3-LE", "C4-LE",       # Central
    "P3-LE", "P4-LE",       # Parietal
    "O1-LE", "O2-LE",       # Occipital
    "F7-LE", "F8-LE",       # Inferior frontal
    "T3-LE", "T4-LE",       # Mid-temporal
    "T5-LE", "T6-LE",       # Posterior temporal
    "FZ-LE", "CZ-LE", "PZ-LE",  # Midline
]
MUMTAZ_N_CHANS = 19
MUMTAZ_NUM_PATCHES = 5
MUMTAZ_PATCH_SIZE = 200
MUMTAZ_INPUT_SAMPLES = 1000  # 5 * 200

# ========================
# CBraMod Model Parameters
# ========================

CBRAMOD_D_MODEL = 200
CBRAMOD_DIM_FEEDFORWARD = 800
CBRAMOD_N_LAYER = 12
CBRAMOD_NHEAD = 8

# ========================
# Channel-Aware CLIP
# ========================

# Architecture
CHANNEL_EMB_DIM = 64           # Per-channel embedding dimension
CHANNEL_SHUFFLE_PROB = 0.5     # Channel shuffle probability
TEXT_CHUNK_SIZE = 512          # Text encoding chunk size

# Channel descriptions
CHANNEL_DESCRIPTIONS_PATH = "data/channel_descriptions.yaml"

# Training
CLIP_BATCH_SIZE = 512
CLIP_NUM_WORKERS = 20
CLIP_MAX_EPOCHS = 200
CLIP_LR = 2e-4
CLIP_LR_EEG_FRAC = 1.0         # EEG encoder LR
CLIP_WEIGHT_DECAY = 1e-4
CLIP_TEMPERATURE = 0.1
CLIP_SEED = 42
CLIP_LOG_EVERY_N_STEPS = 10

# ========================
# Classification (Downstream)
# ========================

CLASSIF_BATCH_SIZE = 64
CLASSIF_NUM_WORKERS = 8
CLASSIF_MAX_EPOCHS = 50
CLASSIF_LR = 5e-5
CLASSIF_WEIGHT_DECAY = 5e-2
CLASSIF_DROPOUT = 0.1
CLASSIF_MULTI_LR = True
CLASSIF_LR_CLASSIFIER_MULTIPLIER = 10.0
CLASSIF_SEED = 42
CLASSIF_HIDDEN_DIMS = [64]

# Few-shot
FEW_SHOT_K_VALUES = [1, 5, 10, 20]

def setup_directories():
    """Create necessary directories"""
    os.makedirs(DATA_ROOT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(TUAB_PREPROCESSED_DIR, exist_ok=True)
    os.makedirs(os.path.join(TUAB_PREPROCESSED_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(TUAB_PREPROCESSED_DIR, 'eval'), exist_ok=True)
