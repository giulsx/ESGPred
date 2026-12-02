"""Step 4: graph-based predictive models and their transductive training."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.nn import GATv2Conv, GCNConv, LayerNorm, SAGEConv, TransformerConv

import config as C
from esgpred.finbert import DEVICE, focal_loss, set_seed

N_CLASSES = len(C.CLASSES)


class GraphTransformerModel(nn.Module):
    def __init__(self, d, h=96, o=N_CLASSES, heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = TransformerConv(d, h, heads=heads, dropout=dropout, edge_dim=1); self.norm1 = LayerNorm(h * heads)
        self.conv2 = TransformerConv(h * heads, h, heads=heads, dropout=dropout, edge_dim=1); self.norm2 = LayerNorm(h * heads)
        self.conv3 = TransformerConv(h * heads, h, heads=2, dropout=dropout, edge_dim=1); self.norm3 = LayerNorm(h * 2)
        self.fc = nn.Linear(h * 2, o); self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = F.dropout(self.norm1(F.elu(self.conv1(x, ei, edge_attr=ea))), p=self.dropout, training=self.training)
        x2 = F.dropout(self.norm2(F.elu(self.conv2(x1, ei, edge_attr=ea))), p=self.dropout, training=self.training) + x1
        return self.fc(self.norm3(F.elu(self.conv3(x2, ei, edge_attr=ea))))


class GATv2Model(nn.Module):
    def __init__(self, d, h=96, o=N_CLASSES, dropout=0.4):
        super().__init__()
        self.conv1 = GATv2Conv(d, h, heads=4, dropout=dropout, edge_dim=1); self.norm1 = LayerNorm(h * 4)
        self.conv2 = GATv2Conv(h * 4, h, heads=4, dropout=dropout); self.norm2 = LayerNorm(h * 4)
        self.conv3 = GATv2Conv(h * 4, h, heads=2, dropout=dropout); self.norm3 = LayerNorm(h * 2)
        self.fc = nn.Linear(h * 2, o); self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = F.dropout(self.norm1(F.elu(self.conv1(x, ei, edge_attr=ea))), p=self.dropout, training=self.training)
        x2 = F.dropout(self.norm2(F.elu(self.conv2(x1, ei))), p=self.dropout, training=self.training) + x1
        return self.fc(self.norm3(F.elu(self.conv3(x2, ei))))


class GCNModel(nn.Module):
    def __init__(self, d, h=96, o=N_CLASSES, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(d, h); self.norm1 = LayerNorm(h)
        self.conv2 = GCNConv(h, h); self.norm2 = LayerNorm(h)
        self.conv3 = GCNConv(h, h); self.norm3 = LayerNorm(h)
        self.fc = nn.Linear(h, o); self.dropout = dropout

    def forward(self, x, ei, ea=None):
        ew = ea.squeeze(-1) if ea is not None and ea.dim() > 1 else ea
        x1 = F.dropout(self.norm1(F.elu(self.conv1(x, ei, edge_weight=ew))), p=self.dropout, training=self.training)
        x2 = F.dropout(self.norm2(F.elu(self.conv2(x1, ei, edge_weight=ew))), p=self.dropout, training=self.training) + x1
        return self.fc(self.norm3(F.elu(self.conv3(x2, ei, edge_weight=ew))))


class GraphSAGEModel(nn.Module):
    def __init__(self, d, h=96, o=N_CLASSES, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(d, h); self.norm1 = LayerNorm(h)
        self.conv2 = SAGEConv(h, h); self.norm2 = LayerNorm(h)
        self.conv3 = SAGEConv(h, h); self.norm3 = LayerNorm(h)
        self.fc = nn.Linear(h, o); self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = F.dropout(self.norm1(F.elu(self.conv1(x, ei))), p=self.dropout, training=self.training)
        x2 = F.dropout(self.norm2(F.elu(self.conv2(x1, ei))), p=self.dropout, training=self.training) + x1
        return self.fc(self.norm3(F.elu(self.conv3(x2, ei))))


MODELS = {"graph_transformer": GraphTransformerModel, "gatv2": GATv2Model,
          "graphsage": GraphSAGEModel, "gcn": GCNModel}


def to_torch(X, u, v, w):
    """Node features and undirected edges (both directions) as tensors."""
    x = torch.tensor(X, dtype=torch.float, device=DEVICE)
    ei = torch.tensor(np.vstack([np.concatenate([u, v]), np.concatenate([v, u])]), dtype=torch.long, device=DEVICE)
    ea = torch.tensor(np.concatenate([w, w]), dtype=torch.float, device=DEVICE).unsqueeze(1)
    return x, ei, ea


def class_weights(y_train):
    """Weights proportional to the inverse square root of the class frequencies."""
    cnt = np.bincount(y_train, minlength=N_CLASSES).astype(np.float64)
    cnt[cnt == 0] = 1
    w = (1.0 / cnt) ** 0.5
    return torch.tensor(w / w.sum() * N_CLASSES, dtype=torch.float, device=DEVICE)


def train_and_predict(name, x, ei, ea, y, masks):
    """Transductive training: the graph contains all reports, but the loss is computed only on
    the training labels. Early stopping on the validation macro-F1 (evaluated every 10 epochs).
    Returns the class probabilities of all nodes and the best validation macro-F1."""
    hp = C.GNN
    set_seed()
    model = MODELS[name](x.shape[1], h=hp["hidden"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"][name], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["t_max"][name])
    yt = torch.tensor(y, dtype=torch.long, device=DEVICE)
    train = torch.tensor(masks["train"], device=DEVICE)
    val = np.where(masks["val"])[0]
    w = class_weights(y[masks["train"]])
    best, state, bad = -1.0, None, 0
    for ep in range(hp["epochs"]):
        model.train(); opt.zero_grad()
        focal_loss(model(x, ei, ea)[train], yt[train], w, hp["gamma"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if ep % hp["eval_every"] == 0:
            model.eval()
            with torch.no_grad():
                pred = model(x, ei, ea).argmax(1).cpu().numpy()
            f1 = f1_score(y[val], pred[val], average="macro")
            if f1 > best:
                best, bad, state = f1, 0, copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        P = F.softmax(model(x, ei, ea).float(), 1).cpu().numpy()
    return P, best
