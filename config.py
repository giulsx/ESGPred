"""Paths and hyperparameters of ESGPred.

Edit DATA_DIR and WORK_DIR before running the scripts. All other values are
the ones used in the paper.
"""
import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
DATA_DIR = os.environ.get("ESGPRED_DATA", "data")      # input data (see data/README.md)
WORK_DIR = os.environ.get("ESGPRED_WORK", "runs")      # outputs: splits, embeddings, results

YEARS = ["2020", "2021", "2022", "2023"]
# For every year: folder with the cleaned .txt reports and CSV with LSEG grades
TXT_DIR = os.path.join(DATA_DIR, "estratti_puliti{year}")
GRADES_CSV = os.path.join(DATA_DIR, "esg_{year}_with_filenames.csv")
COMPANY_MAP_CSV = os.path.join(DATA_DIR, "aziende_ric_matched_with_report_name.csv")  # RIC -> company
COMPANIES_CSV = os.path.join(DATA_DIR, "companies.csv")                               # sector, description

# Column names in the input CSV files
COL_RIC = "Identifier (RIC)"
COL_FILE = "Extracted TXT File"
COL_MAP_RIC, COL_MAP_NAME = "RIC", "Company Report Name"          # columns of COMPANY_MAP_CSV
COL_COMPANY, COL_SECTOR, COL_DESCRIPTION = "Company", "Sector", "Description"   # of COMPANIES_CSV
GRADE_COLS = {
    "ESG": "ESG Score Grade",
    "E": "Environmental Pillar Score Grade",
    "S": "Social Pillar Score Grade",
    "G": "Governance Pillar Score Grade",
}

# ----------------------------------------------------------------------------
# Data and evaluation protocol
# ----------------------------------------------------------------------------
CLASSES = ["A", "B", "C", "D"]          # letter of the LSEG grade (A+, A, A- -> A, ...)
MAX_CHARS = 50_000                      # each report is truncated to its first 50,000 characters
MIN_CHARS = 50                          # reports with shorter extracted text are discarded
SEED = 42
N_FOLDS = 5                             # outer stratified folds (test = 1/5 of the reports)
VAL_FRACTION = 0.10                     # validation = 1/8 of the remaining reports (10% of the data)
N_INNER = 5                             # parts of the training set for out-of-fold embeddings

# ----------------------------------------------------------------------------
# Step 1-2: FinBERT fine-tuning and document embeddings
# ----------------------------------------------------------------------------
FINBERT_NAME = "yiyanghkust/finbert-tone"
FINETUNE = dict(
    lr=1.5e-5, batch=16, epochs=6, patience=2, warmup=0.1, weight_decay=0.01,
    gamma=2.0,                          # focal loss
    chunk_len=512, stride=256, max_chunks=10,
)
SEGMENTATION = "dynamic"                # "dynamic" or "fixedN" (e.g. "fixed10")

# ----------------------------------------------------------------------------
# Step 3: sustainability graphs
# ----------------------------------------------------------------------------
THRESHOLDS = {"semantic": 0.875, "description": 0.15}    # selected on the validation sets
THRESHOLD_GRID = {
    "semantic": [0.80, 0.85, 0.875, 0.90],
    "description": [0.10, 0.15, 0.20, 0.25],
}
SPACY_MODEL = "en_core_web_sm"

# ----------------------------------------------------------------------------
# Step 4: graph-based predictive models
# ----------------------------------------------------------------------------
GNN = dict(
    hidden=96, epochs=600, eval_every=10, patience=50, weight_decay=1e-3, gamma=2.0,
    lr={"gcn": 0.002, "graphsage": 0.002, "gatv2": 0.003, "graph_transformer": 0.002},
    t_max={"gcn": 400, "graphsage": 400, "gatv2": 300, "graph_transformer": 400},
)
MODELS = ["graph_transformer", "gatv2", "graphsage", "gcn"]
