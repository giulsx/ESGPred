"""
Pipeline entry point: data loading -> fine-tuning/embeddings -> NER ->
graph construction -> GNN training -> evaluation.

Example:
    python main.py --embedding jina --graph semantic --model gat

Note: fine-tuning and embedding extraction are time-consuming and cached on
disk (config.CACHE_FILE_*) so you can re-run the rest of the pipeline
(different graph/model) without recomputing them.
"""

import argparse
import os

import numpy as np
import torch

import config
from src.embeddings import finbert, jina
from src.evaluate import evaluate_and_export_errors
from src.graph_construction import build_description_graph, build_sector_graph, build_semantic_graph
from src.models import MODEL_REGISTRY
from src.ner import extract_spacy_entities
from src.preprocessing import load_raw_data
from src.train import train_gnn


def get_embeddings(df, device, embedding_name: str):
    """Load embeddings from cache if present, otherwise extract and save them."""
    cache_path = {
        "finbert": config.CACHE_FILE_EMB_FINBERT,
        "jina": config.CACHE_FILE_EMB_JINA,
    }[embedding_name]

    if os.path.exists(cache_path):
        print(f"Embeddings cache found: {cache_path}")
        checkpoint = torch.load(cache_path, weights_only=False)
        return checkpoint["X_raw"]

    if embedding_name == "finbert":
        X_raw = finbert.extract_finbert_embeddings(df, device, config.FINBERT_FINETUNED_PATH)
    else:
        X_raw = jina.extract_jina_embeddings(df, device)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save({"X_raw": X_raw}, cache_path)
    return X_raw


def get_entities(df):
    if os.path.exists(config.CACHE_FILE_NLP):
        print(f"Entities cache found: {config.CACHE_FILE_NLP}")
        return torch.load(config.CACHE_FILE_NLP, weights_only=False)["entities"]

    entities = extract_spacy_entities(df)
    os.makedirs(os.path.dirname(config.CACHE_FILE_NLP), exist_ok=True)
    torch.save({"entities": entities}, config.CACHE_FILE_NLP)
    return entities


def main():
    parser = argparse.ArgumentParser(description="ESG pipeline: FinBERT/Jina + GNN")
    parser.add_argument("--embedding", choices=["finbert", "jina"], default="finbert")
    parser.add_argument("--graph", choices=["description", "semantic", "sector"], default="description")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="graph_transformer")
    parser.add_argument("--finetune", action="store_true", help="perform fine-tuning of the chosen encoders")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    # 1. Raw data
    df_info = load_raw_data()
    labels = df_info["label"].values

    # 2. (Optional) encoder fine-tuning
    if args.finetune:
        if args.embedding == "finbert":
            finbert.finetune_finbert(df_info, device)
        else:
            jina.download_and_patch_jina()
            jina.finetune_jina(df_info, device)

    # 3. Embeddings (cache-aware)
    X_gnn_input = get_embeddings(df_info, device, args.embedding)

    # 4. Graph
    num_nodes = len(labels)
    if args.graph == "description":
        entities = get_entities(df_info)
        edge_index, edge_attr = build_description_graph(entities, num_nodes, device)
    elif args.graph == "semantic":
        edge_index, edge_attr = build_semantic_graph(X_gnn_input, num_nodes, device)
    else:
        edge_index, edge_attr = build_sector_graph(df_info, device)

    # 5. GNN training
    model_class = MODEL_REGISTRY[args.model]
    model, X_tensor, Y_tensor, mask_train, mask_test, best_f1 = train_gnn(
        model_class, X_gnn_input, labels, edge_index, edge_attr, device
    )

    # 6. Evaluation + export errors
    output_csv = f"errors_{args.embedding}_{args.graph}_{args.model}.csv"
    evaluate_and_export_errors(model, X_tensor, edge_index, edge_attr, Y_tensor, mask_test, df_info, output_csv)


if __name__ == "__main__":
    main()
