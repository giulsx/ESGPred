import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, LayerNorm, SAGEConv, TransformerConv


class GraphTransformerModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=96, out_dim=4, heads=4, dropout=0.3):
        super().__init__()
        self.conv1 = TransformerConv(in_dim, hidden_dim, heads=heads, dropout=dropout, edge_dim=1)
        self.norm1 = LayerNorm(hidden_dim * heads)
        self.conv2 = TransformerConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout, edge_dim=1)
        self.norm2 = LayerNorm(hidden_dim * heads)
        self.conv3 = TransformerConv(hidden_dim * heads, hidden_dim, heads=2, dropout=dropout, edge_dim=1)
        self.norm3 = LayerNorm(hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, out_dim)
        self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = self.norm1(F.elu(self.conv1(x, ei, edge_attr=ea)))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)

        x2 = self.norm2(F.elu(self.conv2(x1, ei, edge_attr=ea)))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x2 = x2 + x1

        x3 = self.norm3(F.elu(self.conv3(x2, ei, edge_attr=ea)))
        return self.fc(x3)


class GATModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=96, out_dim=4, dropout=0.4):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden_dim, heads=4, dropout=dropout, edge_dim=1)
        self.norm1 = LayerNorm(hidden_dim * 4)
        self.conv2 = GATv2Conv(hidden_dim * 4, hidden_dim, heads=4, dropout=dropout)
        self.norm2 = LayerNorm(hidden_dim * 4)
        self.conv3 = GATv2Conv(hidden_dim * 4, hidden_dim, heads=2, dropout=dropout)
        self.norm3 = LayerNorm(hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, out_dim)
        self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = self.norm1(F.elu(self.conv1(x, ei, edge_attr=ea)))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.norm2(F.elu(self.conv2(x1, ei)))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x2 = x2 + x1
        x3 = self.norm3(F.elu(self.conv3(x2, ei)))
        return self.fc(x3)


class GCNModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=96, out_dim=4, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.norm1 = LayerNorm(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm2 = LayerNorm(hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.norm3 = LayerNorm(hidden_dim)
        self.fc = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, ei, ea=None):
        ew = ea.squeeze(-1) if ea is not None and ea.dim() > 1 else ea

        x1 = self.norm1(F.elu(self.conv1(x, ei, edge_weight=ew)))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.norm2(F.elu(self.conv2(x1, ei, edge_weight=ew)))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x2 = x2 + x1
        x3 = self.norm3(F.elu(self.conv3(x2, ei, edge_weight=ew)))
        return self.fc(x3)


class GraphSAGEModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=96, out_dim=4, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.norm1 = LayerNorm(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.norm2 = LayerNorm(hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        self.norm3 = LayerNorm(hidden_dim)
        self.fc = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, ei, ea=None):
        x1 = self.norm1(F.elu(self.conv1(x, ei)))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.norm2(F.elu(self.conv2(x1, ei)))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x2 = x2 + x1
        x3 = self.norm3(F.elu(self.conv3(x2, ei)))
        return self.fc(x3)


MODEL_REGISTRY = {
    "graph_transformer": GraphTransformerModel,
    "gat": GATModel,
    "gcn": GCNModel,
    "graphsage": GraphSAGEModel,
}
