# ESGPred

Code of **"A Modular Framework for ESG Prediction through Domain-Specific Language Modeling and Graph Learning"**.

ESGPred predicts the ESG class (A–D) of a company from its sustainability report in four steps:

1. **Fine-tuning of FinBERT** (`yiyanghkust/finbert-tone`) on the reports, with focal loss and overlapping 512-token windows;
2. **Document embeddings**: mean of the `[CLS]` vectors of the chunks of each report (dynamic segmentation);
3. **Sustainability graphs** among the reports: *semantic* (cosine similarity of the embeddings), *description-based* (Jaccard similarity of the entities in the company descriptions) and *sector-based* (same industrial sector);
4. **Graph-based prediction** with a GNN (Graph Transformer, GATv2, GraphSAGE or GCN) in a transductive setting.

The same pipeline predicts the overall ESG rating (`ESG`) and the Environmental (`E`), Social (`S`) and Governance (`G`) pillars.

## Evaluation protocol

- **Stratified 5-fold cross-validation** at the report level: in each fold, 20% of the reports are used for testing, and the remaining ones are split into training (70%) and validation (10%). Each report is tested exactly once.
- **Validation set for every choice**: early stopping of FinBERT and of the GNNs, graph thresholds; the test set of each fold is used only once.
- **Out-of-fold embeddings**: in each fold, the training set is split into 5 parts and 5 FinBERT models are fine-tuned, each on 4 parts; every training report receives its embedding from the model that did not see it, while validation and test embeddings are averaged over the 5 models. No FinBERT model of a fold sees its test reports.
- **Transductive GNNs**: the graph contains all the reports, but the loss uses only the training labels.
- **Metrics**: Accuracy, macro-averaged Precision, Recall and F1-Score, Quadratic Weighted Kappa (QWK) and MAE, reported as mean ± standard deviation over the five folds; class-wise metrics and confusion matrices on the pooled out-of-fold predictions.

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

A GPU is strongly recommended (experiments were run on an NVIDIA A100 40 GB).

## Usage

The CSV files with the ESG classes and the company metadata are provided in `data/`; the text of the
reports must be added as described in [`data/README.md`](data/README.md). Then:

```bash
# 1. dataset index, company metadata, folds, tokens and description entities
python prepare_data.py

# 2. out-of-fold FinBERT fine-tuning and embeddings (5 folds x 5 models)
python finetune_finbert.py --target ESG

# 3. graph thresholds selected on the validation sets (Graph Transformer)
python select_thresholds.py

# 4. GNNs on the three sustainability graphs
python train_gnn.py --target ESG

# 5. results tables
python evaluate.py --target ESG
```

For a single ESG pillar, repeat steps 2, 4 and 5 with `--target E`, `S` or `G` (the thresholds selected for the overall rating are reused), e.g.:

```bash
python finetune_finbert.py --target G
python train_gnn.py --target G --models graph_transformer
python evaluate.py --target G
```

To use fixed instead of dynamic segmentation, add `--segmentation fixed10` (or any `fixedN`) to steps 2, 4 and 5.

All steps are resumable: models and folds that have already been computed are skipped.
Outputs are written to `runs/` (set `WORK_DIR` in `config.py` or the `ESGPRED_WORK` environment variable to change it).

## Repository structure

```
config.py                 paths and hyperparameters
prepare_data.py           dataset index, metadata, folds, tokens, description entities
finetune_finbert.py       Steps 1-2: out-of-fold FinBERT fine-tuning and embeddings
select_thresholds.py      threshold selection on the validation sets, graph statistics
train_gnn.py              Steps 3-4: sustainability graphs and GNN training
evaluate.py               mean ± SD tables, class-wise metrics, confusion matrices
esgpred/
  data.py                 index, metadata, folds and labels
  finbert.py              chunking, fine-tuning and embeddings
  graphs.py               semantic, description-based and sector-based graphs; homophily
  gnn.py                  Graph Transformer, GATv2, GraphSAGE, GCN and their training
  runner.py               five-fold experiments and stored predictions
  evaluation.py           metrics
```

## Main hyperparameters

| Component | Setting |
|---|---|
| FinBERT fine-tuning | lr 1.5e-5, batch 16, AdamW, weight decay 0.01, linear warm-up 10%, max 6 epochs, early stopping (patience 2) on validation macro-F1; focal loss (γ = 2) with inverse-frequency class weights; 512-token windows, stride 256, max 10 per report; first 50,000 characters |
| Embeddings | mean of the `[CLS]` vectors of consecutive 510-token chunks (dynamic segmentation) |
| Graphs | semantic: cosine > 0.875; description-based: Jaccard > 0.15 (no edges between reports of the same company); sector-based: same sector |
| GNNs | 3 layers, hidden size 96; AdamW (lr 0.002, 0.003 for GATv2; weight decay 1e-3), cosine annealing; focal loss (γ = 2) with inverse-square-root class weights; max 600 epochs, validation every 10 epochs, patience 50 evaluations; node features scaled with a RobustScaler fitted on the training reports |
