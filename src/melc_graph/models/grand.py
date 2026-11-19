from __future__ import annotations

import copy
from typing import Optional

import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GrandConfig


def normalize_adjacency(adj: sparse.spmatrix) -> torch.Tensor:
    """Compute symmetric normalized adjacency A_hat = D^{-1/2} (A + I) D^{-1/2} as sparse COO."""
    n = adj.shape[0]
    adj_with_loops = (adj + sparse.eye(n, format="csr", dtype=np.float32)).tocsr()
    deg = np.asarray(adj_with_loops.sum(axis=1)).ravel()
    deg_inv_sqrt = np.where(deg > 0.0, np.power(deg, -0.5), 0.0).astype(np.float32)
    d_mat = sparse.diags(deg_inv_sqrt, format="csr")
    norm = (d_mat @ adj_with_loops @ d_mat).tocoo()

    indices = torch.from_numpy(np.vstack((norm.row, norm.col)).astype(np.int64))
    values = torch.from_numpy(norm.data.astype(np.float32))
    return torch.sparse_coo_tensor(
        indices, values, size=norm.shape, check_invariants=False
    ).coalesce()


def drop_node(x: torch.Tensor, drop_rate: float, training: bool) -> torch.Tensor:
    """Randomly zero entire node feature vectors with probability drop_rate."""
    if not training or drop_rate <= 0.0:
        return x
    keep_prob = 1.0 - drop_rate
    mask = torch.bernoulli(torch.full((x.size(0), 1), keep_prob, device=x.device))
    return (x * mask) / keep_prob


def random_propagate(
    x: torch.Tensor,
    norm_adj: torch.Tensor,
    order: int,
    dropnode_rate: float,
    training: bool,
) -> torch.Tensor:
    """GRAND random propagation: DropNode followed by averaged K-step graph diffusion."""
    x_dropped = drop_node(x, dropnode_rate, training=training)
    h = x_dropped
    acc = h
    for _ in range(order):
        h = torch.sparse.mm(norm_adj, h)
        acc = acc + h
    return acc / float(order + 1)


def consistency_loss(log_probs_list: list[torch.Tensor], temperature: float = 0.5) -> torch.Tensor:
    """Consistency regularization loss across S stochastic graph augmentations."""
    probs = [torch.exp(lp) for lp in log_probs_list]
    avg_p = torch.stack(probs, dim=0).mean(dim=0)
    sharpened = torch.pow(avg_p.clamp_min(1e-8), 1.0 / temperature)
    target = (sharpened / sharpened.sum(dim=1, keepdim=True)).detach()
    loss = sum(torch.mean(torch.sum((p - target) ** 2, dim=1)) for p in probs)
    return loss / float(len(probs))


class GRANDClassifier(nn.Module):
    """MLP prediction head used inside the GRAND framework (Feng et al., NeurIPS 2020)."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        num_classes: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.fc2(h)
        return F.log_softmax(logits, dim=-1)


def train_grand(
    features: np.ndarray,
    adjacency: sparse.spmatrix,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    cfg: Optional[GrandConfig] = None,
    seed: int = 42,
    device: Optional[str] = None,
) -> tuple[GRANDClassifier, np.ndarray, dict[str, list[float]]]:
    """Train a GRAND node classifier with early stopping on validation loss."""
    cfg = cfg or GrandConfig()
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    x = torch.from_numpy(np.array(features, dtype=np.float32, copy=True)).to(dev)
    y = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True)).to(dev)
    norm_adj = normalize_adjacency(adjacency).to(dev)

    tr_idx = torch.from_numpy(np.array(train_mask, dtype=bool, copy=True)).to(dev)
    va_idx = torch.from_numpy(np.array(val_mask, dtype=bool, copy=True)).to(dev)

    model = GRANDClassifier(
        in_features=x.size(1),
        hidden_dim=cfg.hidden_dim,
        num_classes=2,
        dropout=cfg.dropout,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()

        aug_log_probs: list[torch.Tensor] = []
        sup_loss = torch.tensor(0.0, device=dev)
        for _ in range(cfg.sample):
            x_prop = random_propagate(
                x,
                norm_adj,
                order=cfg.order,
                dropnode_rate=cfg.dropnode_rate,
                training=True,
            )
            log_p = model(x_prop)
            aug_log_probs.append(log_p)
            sup_loss = sup_loss + F.nll_loss(log_p[tr_idx], y[tr_idx])

        sup_loss = sup_loss / float(cfg.sample)
        cons_loss = consistency_loss(aug_log_probs, temperature=cfg.temperature)
        total_loss = sup_loss + cfg.lam * cons_loss
        total_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            x_eval = random_propagate(
                x,
                norm_adj,
                order=cfg.order,
                dropnode_rate=0.0,
                training=False,
            )
            eval_log_p = model(x_eval)
            val_loss = float(F.nll_loss(eval_log_p[va_idx], y[va_idx]).item())

        history["train_loss"].append(float(total_loss.item()))
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        x_eval = random_propagate(
            x,
            norm_adj,
            order=cfg.order,
            dropnode_rate=0.0,
            training=False,
        )
        probs = torch.exp(model(x_eval))[:, 1].cpu().numpy().astype(np.float32)

    return model, probs, history
