"""
Centralized configuration: data paths, model paths, and hyperparameters.

All paths are relative to DATA_DIR / MODELS_DIR, overridable via environment
variables, so anyone cloning the repo only needs to place their data in ./data
(or export ESG_DATA_DIR) without changing the code.
"""

import os

# BASE DIRECTORIES
DATA_DIR = os.environ.get("ESG_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
MODELS_DIR = os.environ.get("ESG_MODELS_DIR", os.path.join(os.path.dirname(__file__), "models"))
CACHE_DIR = os.environ.get("ESG_CACHE_DIR", os.path.join(os.path.dirname(__file__), "cache"))

# LABELS
GRADE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}
INV_GRADE_MAP = {v: k for k, v in GRADE_MAP.items()}
NUM_LABELS = 4

# PATHS FOR ESG REPORTS BY YEAR
YEARLY_PATHS = {
    "2020": {
        "csv": os.path.join(DATA_DIR, "report2020", "esg_2020_with_filenames.csv"),
        "txt": os.path.join(DATA_DIR, "report2020", "estratti_puliti2020", "estratti_puliti2020"),
    },
    "2021": {
        "csv": os.path.join(DATA_DIR, "report2021", "esg_2021_with_filenames.csv"),
        "txt": os.path.join(DATA_DIR, "report2021", "estratti_puliti2021", "estratti_puliti2021"),
    },
    "2022": {
        "csv": os.path.join(DATA_DIR, "report2022", "esg_2022_with_filenames.csv"),
        "txt": os.path.join(DATA_DIR, "report2022", "estratti_puliti2022", "estratti_puliti2022"),
    },
    "2023": {
        "csv": os.path.join(DATA_DIR, "report2023", "esg_2023_with_filenames.csv"),
        "txt": os.path.join(DATA_DIR, "report2023", "estratti_puliti2023", "estratti_puliti2023"),
    },
}

# PATHS FOR COMPANY METADATA
PATH_AZIENDE_RIC = os.path.join(DATA_DIR, "aziende-ric", "aziende_ric_matched_with_report_name.csv")
PATH_COMPANIES = os.path.join(DATA_DIR, "companies", "companies.csv")

# FINE-TUNED MODELS
FINBERT_BASE_MODEL = "yiyanghkust/finbert-tone"
FINBERT_FINETUNED_PATH = os.path.join(MODELS_DIR, "finbert_finetuned_best")

JINA_BASE_MODEL = "jinaai/jina-embeddings-v2-base-en"
JINA_LOCAL_PATCHED_DIR = os.path.join(MODELS_DIR, "jina-local-patched")
JINA_FINETUNED_WEIGHTS = os.path.join(MODELS_DIR, "jina_sliding_best.pt")

# Path of the model used for embedding extraction "FinBERT"
# switch between FINBERT_FINETUNED_PATH and JINA_LOCAL_PATCHED_DIR depending on the experiment
PATH_SAVED_MODEL = JINA_LOCAL_PATCHED_DIR

# CACHE EMBEDDINGS / NER 
CACHE_FILE_EMB_FINBERT = os.path.join(CACHE_DIR, "cache_embeddings_finbert.pt")
CACHE_FILE_EMB_JINA = os.path.join(CACHE_DIR, "cache_embeddings_jina.pt")
CACHE_FILE_EMB_FINBERT_10SPLIT = os.path.join(CACHE_DIR, "cache_embeddings_finbert_10split.pt") 
CACHE_FILE_NLP = os.path.join(CACHE_DIR, "cache_entities_spacy.pt")

# HYPERPARAMETERS
SEED = 42
BATCH_SIZE = 8
GRADIENT_ACC_STEPS = 2

# Fine-tuning FinBERT
FINBERT_EPOCHS = 4
FINBERT_LR = 1.5e-5

# Fine-tuning Jina
JINA_EPOCHS = 8
JINA_LR = 1e-5
JINA_CHUNK_SIZE = 512
JINA_MAX_CHUNKS = 10
JINA_STRIDE = 256

# Graph construction
JACCARD_THRESHOLD = 0.30
COSINE_THRESHOLD = 0.60

# GNN Training
GNN_HIDDEN_DIM = 96
GNN_EPOCHS = 600
GNN_PATIENCE = 50
FOCAL_LOSS_GAMMA = 2.0
