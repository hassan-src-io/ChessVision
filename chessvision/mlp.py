"""A small multilayer perceptron written in NumPy (no deep-learning framework).

Used by the square classifier, so ChessVision can learn piece appearance on
machines where PyTorch cannot run. Softmax cross-entropy loss, ReLU hidden
layers, He initialisation, mini-batch Adam, L2 weight decay.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


class MLP:
    def __init__(self, n_in: int, hidden: Sequence[int], n_out: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for a, c in zip(sizes[:-1], sizes[1:]):
            self.W.append((rng.standard_normal((a, c)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.b.append(np.zeros(c, np.float32))
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    # ---------------------------------------------------------------- forward
    def _forward(self, X: np.ndarray):
        acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0) if i < len(self.W) - 1 else z
            acts.append(h)
        return acts

    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def normalise(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.softmax(self._forward(self.normalise(np.asarray(X, np.float32)))[-1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ---------------------------------------------------------------- training
    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None, epochs: int = 20,
            batch: int = 256, lr: float = 1e-3, weight_decay: float = 1e-4,
            class_weight: Optional[np.ndarray] = None, verbose: bool = True, seed: int = 0):
        X = np.asarray(X, np.float32)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        Xn = self.normalise(X)
        n = len(Xn)
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        history = []
        for epoch in range(epochs):
            order = rng.permutation(n)
            step_lr = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))  # cosine decay
            total = 0.0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = Xn[idx], y[idx]
                acts = self._forward(xb)
                p = self.softmax(acts[-1])
                w = class_weight[yb] if class_weight is not None else np.ones(len(yb), np.float32)
                total += float(-(w * np.log(p[np.arange(len(yb)), yb] + 1e-9)).sum())
                grad = p
                grad[np.arange(len(yb)), yb] -= 1.0
                grad *= (w / w.sum())[:, None]
                gW, gb = [None] * len(self.W), [None] * len(self.b)
                for i in range(len(self.W) - 1, -1, -1):
                    gW[i] = acts[i].T @ grad + weight_decay * self.W[i]
                    gb[i] = grad.sum(axis=0)
                    if i > 0:
                        grad = (grad @ self.W[i].T) * (acts[i] > 0)
                t += 1
                grads = gW + gb
                for k, (pk, gk) in enumerate(zip(params, grads)):
                    m[k] = b1 * m[k] + (1 - b1) * gk
                    v[k] = b2 * v[k] + (1 - b2) * gk * gk
                    mh = m[k] / (1 - b1 ** t)
                    vh = v[k] / (1 - b2 ** t)
                    pk -= (step_lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
            row = {"epoch": epoch + 1, "loss": total / n}
            if X_val is not None:
                row["val_acc"] = float((self.predict(X_val) == y_val).mean())
            history.append(row)
            if verbose:
                print(row, flush=True)
        return history

    # ---------------------------------------------------------------- io
    def save(self, path: str, **extra) -> None:
        arrays = {f"W{i}": W for i, W in enumerate(self.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez_compressed(path, mean=self.mean, std=self.std, n_layers=len(self.W), **arrays, **extra)

    @classmethod
    def load(cls, path: str) -> "MLP":
        data = np.load(path, allow_pickle=False)
        n = int(data["n_layers"])
        obj = cls.__new__(cls)
        obj.W = [data[f"W{i}"] for i in range(n)]
        obj.b = [data[f"b{i}"] for i in range(n)]
        obj.mean, obj.std = data["mean"], data["std"]
        return obj
