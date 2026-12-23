"""Lesson 01: the same circle network, now in PyTorch.

Run: pip install torch numpy
     python experiments/01_neural_network_pytorch.py
"""
import importlib

import torch
from torch import nn

scratch = importlib.import_module("01_neural_network_from_scratch")   # reuse the same data

X, y = (torch.tensor(a, dtype=torch.float32) for a in scratch.make_circle())
X_train, y_train, X_val, y_val = X[:240], y[:240], X[240:], y[240:]

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
loss_fn = nn.BCEWithLogitsLoss()                       # sigmoid + cross-entropy in one
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(3001):
    loss = loss_fn(model(X_train), y_train)            # forward + loss
    optimizer.zero_grad()                              # clear old gradients
    loss.backward()                                    # backprop
    optimizer.step()                                   # w = w - lr * gradient
    if epoch in (0, 100, 500, 1000, 3000):
        with torch.no_grad():                          # validation: no learning
            val_loss = loss_fn(model(X_val), y_val)
        print(f"epoch {epoch:4d}  train loss {loss.item():.3f}  val loss {val_loss.item():.3f}")

with torch.no_grad():
    val_acc = ((model(X_val) >= 0) == y_val.bool()).float().mean().item()
print(f"validation accuracy {val_acc:.1%}")
print("learnable numbers:", sum(p.numel() for p in model.parameters()))
