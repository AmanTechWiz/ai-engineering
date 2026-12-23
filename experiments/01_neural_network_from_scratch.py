"""Lesson 01: a neural network from scratch, using only NumPy.

Task: is a point inside a circle (1) or outside (0)?
Network: 2 inputs -> hidden ReLU neurons -> 1 sigmoid output.
Run: python experiments/01_neural_network_from_scratch.py

Based on Phase 3 of AI Engineering from Scratch (MIT licence):
https://github.com/rohitg00/ai-engineering-from-scratch
"""
import numpy as np

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])


def train_perceptron(X, y, epochs=1000, lr=0.1):
    """One neuron with a yes/no step. Returns weights, bias, and epochs used (None = never solved)."""
    w, b = np.zeros(2), 0.0
    for epoch in range(1, epochs + 1):
        errors = 0
        for xi, target in zip(X, y):
            pred = int(w @ xi + b >= 0)
            error = target - pred
            errors += abs(error)
            w = w + lr * error * xi
            b = b + lr * error
        if errors == 0:
            return w, b, epoch
    return w, b, None


def make_circle(n=300, seed=42):
    """Random points in a square. Label 1 if inside a circle of radius 0.6."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 0.36).astype(float).reshape(-1, 1)
    return X, y


class Network:
    def __init__(self, n_in, n_hidden, activation="relu", seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 1))
        self.b2 = np.zeros(1)
        self.activation = activation

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1                      # weighted sums, hidden layer
        self.h = np.maximum(0, self.z1) if self.activation == "relu" else self.z1
        self.z2 = self.h @ self.W2 + self.b2                 # weighted sum, output
        self.p = 1 / (1 + np.exp(-self.z2))                  # sigmoid -> probability
        return self.p

    def loss(self, y):
        p = np.clip(self.p, 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))   # cross-entropy

    def backward(self, y):
        n = len(y)
        dz2 = (self.p - y) / n                               # blame at the output
        self.dW2 = self.h.T @ dz2
        self.db2 = dz2.sum(axis=0)
        dh = dz2 @ self.W2.T                                 # pass blame back to hidden
        dz1 = dh * (self.z1 > 0) if self.activation == "relu" else dh   # ReLU slope: 1 or 0
        self.dW1 = self.X.T @ dz1
        self.db1 = dz1.sum(axis=0)

    def update(self, lr):
        self.W1 -= lr * self.dW1
        self.b1 -= lr * self.db1
        self.W2 -= lr * self.dW2
        self.b2 -= lr * self.db2


def accuracy(net, X, y):
    return float(((net.forward(X) >= 0.5) == y).mean())


def train(net, X, y, X_val, y_val, epochs=3000, lr=0.5, snapshots=()):
    history, saved = [], {}
    for epoch in range(epochs + 1):
        net.forward(X_val)
        val_loss = net.loss(y_val)
        net.forward(X)
        history.append((net.loss(y), val_loss))
        if epoch in snapshots:
            saved[epoch] = [a.copy() for a in (net.W1, net.b1, net.W2, net.b2)]
        net.backward(y)
        net.update(lr)
    return history, saved


def gradient_check(net, X, y, tiny=1e-5):
    """Compare backprop's gradient with the 'nudge it and see' slope for every weight in W1."""
    net.forward(X)
    net.backward(y)
    backprop = net.dW1.copy()
    nudged = np.zeros_like(net.W1)
    for i in np.ndindex(net.W1.shape):
        old = net.W1[i]
        net.W1[i] = old + tiny
        net.forward(X)
        up = net.loss(y)
        net.W1[i] = old - tiny
        net.forward(X)
        down = net.loss(y)
        net.W1[i] = old
        nudged[i] = (up - down) / (2 * tiny)
    return float(np.abs(backprop - nudged).max())


if __name__ == "__main__":
    print("1) One neuron on logic gates")
    for name, y in [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("XOR", XOR_Y)]:
        _, _, used = train_perceptron(XOR_X, y)
        print(f"   {name}: {'solved in ' + str(used) + ' epochs' if used else 'NOT solved after 1000 epochs'}")

    X, y = make_circle()
    X_train, y_train, X_val, y_val = X[:240], y[:240], X[240:], y[240:]

    print("2) Does our backprop match the nudge test?")
    print(f"   biggest difference: {gradient_check(Network(2, 8), X_train, y_train):.1e}")

    print("3) Train 2 -> 8 -> 1 on the circle")
    net = Network(2, 8)
    history, _ = train(net, X_train, y_train, X_val, y_val)
    for e in (0, 100, 500, 1000, 3000):
        print(f"   epoch {e:4d}  train loss {history[e][0]:.3f}  val loss {history[e][1]:.3f}")
    print(f"   accuracy: train {accuracy(net, X_train, y_train):.1%}, validation {accuracy(net, X_val, y_val):.1%}")
    print(f"   always answering 'outside' would score {1 - y_val.mean():.1%} on validation")

    print("4) Change the hidden layer")
    for n, act in [(8, "none"), (1, "relu"), (2, "relu"), (3, "relu"), (8, "relu"), (32, "relu")]:
        net = Network(2, n, act)
        train(net, X_train, y_train, X_val, y_val)
        print(f"   {n:2d} hidden, {act:4s}: train {accuracy(net, X_train, y_train):.1%}, validation {accuracy(net, X_val, y_val):.1%}")
