"""
Common training loop for the 4 GNN architectures (Graph Transformer, GAT, GCN, GraphSAGE).
"""

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from tqdm.auto import tqdm

from config import FOCAL_LOSS_GAMMA, GNN_EPOCHS, GNN_HIDDEN_DIM, GNN_PATIENCE, NUM_LABELS, SEED


def _focal_loss(logits, labels, alpha, gamma=FOCAL_LOSS_GAMMA):
    ce_loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    pt = torch.exp(-ce_loss)
    alpha_t = alpha[labels] if alpha.device == logits.device else alpha.to(logits.device)[labels]
    return (alpha_t * (1 - pt) ** gamma * ce_loss).mean()


def prepare_split_and_scale(X_gnn_input, labels, device):
    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=labels, random_state=SEED)

    mask_train = torch.zeros(len(labels), dtype=torch.bool, device=device)
    mask_train[train_idx] = True
    mask_test = torch.zeros(len(labels), dtype=torch.bool, device=device)
    mask_test[test_idx] = True

    scaler = RobustScaler()
    X_scaled = X_gnn_input.copy()
    X_scaled[train_idx] = scaler.fit_transform(X_scaled[train_idx])
    X_scaled[test_idx] = scaler.transform(X_scaled[test_idx])

    X_tensor = torch.tensor(X_scaled, dtype=torch.float, device=device)
    Y_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    return X_tensor, Y_tensor, mask_train, mask_test


def train_gnn(model_class, X_gnn_input, labels, edge_index, edge_attr, device, lr=0.002, t_max=400):
    X_tensor, Y_tensor, mask_train, mask_test = prepare_split_and_scale(X_gnn_input, labels, device)

    model = model_class(in_dim=X_gnn_input.shape[1], hidden_dim=GNN_HIDDEN_DIM).to(device)

    class_counts = torch.bincount(Y_tensor[mask_train])
    class_weights = (1.0 / class_counts.float()) ** 0.5
    class_weights = class_weights / class_weights.sum() * NUM_LABELS

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)

    best_f1, best_state, patience_counter = 0.0, None, 0
    pbar = tqdm(range(GNN_EPOCHS), desc="Epochs")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()
        out = model(X_tensor, edge_index, edge_attr)
        loss = _focal_loss(out[mask_train], Y_tensor[mask_train], class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                preds = out.argmax(dim=1)
                f1_test = f1_score(Y_tensor[mask_test].cpu(), preds[mask_test].cpu(), average="macro")
                pbar.set_postfix({"loss": f"{loss.item():.3f}", "f1": f"{f1_test:.3f}"})

                if f1_test > best_f1:
                    best_f1 = f1_test
                    best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= GNN_PATIENCE:
                        break

    if best_state:
        model.load_state_dict(best_state)
        print(f"Best model reloaded. Macro F1: {best_f1:.3f}")

    return model, X_tensor, Y_tensor, mask_train, mask_test, best_f1
