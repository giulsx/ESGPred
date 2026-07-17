# A Modular Framework for ESG Prediction through Domain-Specific Language Modeling and Graph Learning

## Table of Contents
- [Description](#-description)
- [Main Features](#-main-features)
- [Project Structure](#-pipeline)
- [Setup](#-setup)
- [Usage](#-usage)
- [Citation](#-citation)


## Description
**ESGPred** is a framework for predicting corporate ESG performance from sustainability reports. It combines domain-specific language modeling with graph-based learning: sustainability reports are embedded using a fine-tuned language model and represented as nodes in a graph, letting the framework capture relationships between companies rather than treating each report as an isolated document.

## Main Features
* **Domain-Adapted Embeddings:** fine-tunes a language model on ESG-labeled reports with Focal Loss, producing document embeddings specialized for sustainability text rather than generic financial language.
* **Relational Graph Modeling:** represents sustainability reports as graph nodes instead of isolated documents, enabling information propagation between related companies.
* **Multiple Graph Construction Strategies:** builds edges via semantic similarity, descriptive similarity or shared industry sector.
* **Multi-Architecture GNN Support:** native support for Graph Transformer, GATv2, GraphSAGE, and GCN, interchangeable independently of the graph type.
* **Multi-Target Prediction:** generalizes to the overall ESG score and its individual Environmental, Social, and Governance components without pipeline changes.

## Project Structure
```
ESGPred/
├── .gitignore                 # Git ignore rules
├── README.md                  # Project documentation
├── config.py                  # Default configuration and settings
├── main.py                    # Main pipeline entry point
├── requirements.txt           # Python dependencies
├── data/                      # Raw and processed dataset files
│   ├── aziende-ric/           # Company matching metadata
│   │   └── aziende_ric_matched_with_report_name.csv
│   ├── companies/             # Company profile metadata
│   │   └── companies.csv
│   ├── report2020/            # 2020 ESG reports and metadata
│   │   ├── esg_2020_with_filenames.csv
│   │   └── estratti_puliti2020/
│   │       └── estratti_puliti2020/
│   ├── report2021/            # 2021 ESG reports and metadata
│   │   ├── esg_2021_with_filenames.csv
│   │   └── estratti_puliti2021/
│   │       └── estratti_puliti2021/
│   ├── report2022/            # 2022 ESG reports and metadata
│   │   ├── esg_2022_with_filenames.csv
│   │   └── estratti_puliti2022/
│   │       └── estratti_puliti/
│   └── report2023/            # 2023 ESG reports and metadata
│       ├── esg_2023_with_filenames.csv
│       └── estratti_puliti2023/
│           └── estratti_puliti2023/
└── src/                       # Source code package
    ├── __init__.py            # Package initializer
    ├── embeddings/            # Embedding model implementations
    │   ├── __init__.py
    │   ├── finbert.py          # FinBERT-based embeddings and fine-tuning
    │   └── jina.py             # Jina embedding support
    ├── evaluate.py            # Evaluation metrics and reports
    ├── graph_construction.py   # Graph building functions
    ├── models.py              # Graph neural network architectures
    ├── ner.py                 # Named entity extraction for profile graphs
    ├── preprocessing.py       # Preprocessing and text chunking
    └── train.py               # Training and validation loop
```

## Setup
1. Clone the repository:

```bash
git clone [https://github.com/your-username/ESGPred.git](https://github.com/giulsx/ESGPred.git)
cd ESGPred
```

2. Create and activate a Python virtual environment:

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

3. Install PyTorch and related packages using the appropriate wheel index for your CUDA version.
   - If you have CUDA 12.4:

```bash
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

   - If you do not use CUDA or want the CPU-only build, use the official PyTorch command from https://pytorch.org.

4. Install the remaining Python dependencies:

```bash
pip install -r requirements.txt
```

5. Download the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

## Usage
```bash
# Full pipeline: FinBERT embeddings + description graph + graph transformer
python main.py --embedding finbert --graph description --model graph_transformer

# Include encoder fine-tuning (otherwise requires pretrained weights in ./models)
python main.py --embedding finbert --graph description --model graph_transformer --finetune
```

Available options:
- `--embedding`: `finbert` | `jina`
- `--graph`: `description` | `semantic` | `sector`
- `--model`: `graph_transformer` | `gat` | `gcn` | `graphsage`

Embeddings and NER entities are cached in `./cache` on first computation to
avoid recomputing them when only the graph type or GNN architecture changes.

## Citation
If you use this code, please cite the paper:

```bibtex
@article{ESGPred2026,
  title     = {A Modular Framework for ESG Prediction through Domain-Specific Language Modeling and Graph Learning},
  author    = {Sofia Baiocco, Gianluca Bonifazi, Christopher Buratti, Camilla Mazzoli, Michele Marchetti, Federica Parlapiano, Giulia Quaglieri, Davide Traini, Domenico Ursino, Luca Virgili},
  journal = {Under Review},
  year      = {2026}
}
```
