import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.utils import from_scipy_sparse_matrix
from tqdm.auto import tqdm

from config import COSINE_THRESHOLD, JACCARD_THRESHOLD, PATH_AZIENDE_RIC, PATH_COMPANIES, YEARLY_PATHS

# company description similarity graph
def build_description_graph(entity_docs, num_nodes, device, threshold: float = JACCARD_THRESHOLD):
    print(f"Building description graph (threshold > {threshold})...")
    vectorizer = CountVectorizer(binary=True, min_df=2)
    X_entities = vectorizer.fit_transform(entity_docs)

    intersection = X_entities.dot(X_entities.T).toarray()
    x_sum = np.array(X_entities.sum(axis=1)).flatten()
    x_sum_matrix = np.tile(x_sum, (len(x_sum), 1))
    union = x_sum_matrix + x_sum_matrix.T - intersection

    with np.errstate(divide="ignore", invalid="ignore"):
        description_matrix = np.nan_to_num(intersection / union, nan=0.0)
    np.fill_diagonal(description_matrix, 0)

    edge_list, edge_weights = [], []
    for i in tqdm(range(num_nodes), desc="Building Edges"):
        valid_neighbors = np.where(description_matrix[i] > threshold)[0]
        for j in valid_neighbors:
            edge_list.append([i, j])
            edge_weights.append(description_matrix[i][j])

    return _finalize_graph(edge_list, edge_weights, num_nodes, device)

# semantic report similarity graph
def build_semantic_graph(X_gnn_input, num_nodes, device, threshold: float = COSINE_THRESHOLD):
    print(f"Building semantic graph (cosine threshold > {threshold})...")
    bert_sim = cosine_similarity(X_gnn_input)
    np.fill_diagonal(bert_sim, 0)

    edge_list, edge_weights = [], []
    for i in tqdm(range(num_nodes), desc="Building Edges"):
        valid_neighbors = np.where(bert_sim[i] > threshold)[0]
        for j in valid_neighbors:
            edge_list.append([i, j])
            edge_weights.append(bert_sim[i][j])

    return _finalize_graph(edge_list, edge_weights, num_nodes, device)

#sector-based graph
def build_sector_graph(df_info, device):
    csv_list = [paths["csv"] for paths in YEARLY_PATHS.values()]
    df_list = []
    for p in csv_list:
        if os.path.exists(p):
            t = pd.read_csv(p, sep=None, engine="python")
            t.columns = t.columns.str.strip()
            t = t.rename(columns={"Extracted TXT File": "filename", "Identifier (RIC)": "RIC"})
            if "filename" in t.columns and "RIC" in t.columns:
                df_list.append(t[["filename", "RIC"]])
    df_report = pd.concat(df_list, ignore_index=True).drop_duplicates("filename") if df_list else pd.DataFrame(columns=["filename", "RIC"])

    if os.path.exists(PATH_AZIENDE_RIC):
        df_mapping = pd.read_csv(PATH_AZIENDE_RIC).rename(columns={"Identifier (RIC)": "RIC"}).drop_duplicates("RIC")
    else:
        df_mapping = pd.DataFrame(columns=["RIC", "Company Report Name"])

    if os.path.exists(PATH_COMPANIES):
        df_companies = pd.read_csv(PATH_COMPANIES)
        if "Company" in df_companies.columns:
            df_companies = df_companies.rename(columns={"Company": "Company Report Name"})
        sector_col = next(
            (c for c in ["Sector", "TRBC Economic Sector Name", "Industry", "GICS Sector"] if c in df_companies.columns),
            None,
        )
        df_companies["Sector_Agg"] = df_companies[sector_col] if sector_col else "Unknown"
        df_companies["Ck"] = df_companies["Company Report Name"].astype(str).str.upper().str.strip()
        df_companies = df_companies.drop_duplicates("Ck")
    else:
        df_companies = pd.DataFrame(columns=["Ck", "Sector_Agg"])

    meta = df_info.copy()
    meta["filename"] = meta["Extracted TXT File"]
    meta = pd.merge(meta, df_report, on="filename", how="left")
    meta = pd.merge(meta, df_mapping[["RIC", "Company Report Name"]], on="RIC", how="left")
    meta["Ck"] = meta["Company Report Name"].astype(str).str.upper().str.strip()
    meta = pd.merge(meta, df_companies[["Ck", "Sector_Agg"]], on="Ck", how="left")
    meta["Sector_Agg"] = meta["Sector_Agg"].fillna("Unknown")
    sectors = meta["Sector_Agg"].values

    adj_matrix = (sectors[:, None] == sectors[None, :]).astype(float)
    unknown_mask = (sectors == "Unknown") | (sectors == "NAN")
    adj_matrix[unknown_mask, :] = 0
    adj_matrix[:, unknown_mask] = 0
    np.fill_diagonal(adj_matrix, 0)

    if adj_matrix.sum() == 0:
        raise ValueError("No edges created: check the merge or the column names in companies.csv.")

    adj_sparse = sp.coo_matrix(adj_matrix)
    edge_index, edge_weights = from_scipy_sparse_matrix(adj_sparse)
    edge_index = edge_index.to(device)
    edge_attr = edge_weights.unsqueeze(1).float().to(device)
    return edge_index, edge_attr


def _finalize_graph(edge_list, edge_weights, num_nodes, device):
    if not edge_list:
        raise ValueError("No edges created: lower the similarity threshold.")
    edges_np = np.array(edge_list).T
    adj_sparse = sp.coo_matrix((edge_weights, (edges_np[0], edges_np[1])), shape=(num_nodes, num_nodes))
    edge_index = from_scipy_sparse_matrix(adj_sparse)[0].to(device)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1).to(device)
    print(f"Graph ready: {edge_index.shape[1]} edges with {num_nodes} nodes.")
    return edge_index, edge_attr
