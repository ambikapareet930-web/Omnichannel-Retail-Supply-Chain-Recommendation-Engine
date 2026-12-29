"""Implicit-feedback ALS (Hu, Koren and Volinsky, 2008) written with NumPy."""
import numpy as np


class ImplicitALS:
    def __init__(self, rank=8, reg=1.0, alpha=10.0, iterations=12, seed=42):
        self.rank, self.reg, self.alpha = rank, reg, alpha
        self.iterations, self.seed = iterations, seed

    def _solve(self, R, fixed):
        gram = fixed.T @ fixed + self.reg * np.eye(self.rank)
        out = np.zeros((R.shape[0], self.rank))
        for i, row in enumerate(R):
            idx = np.nonzero(row)[0]
            if idx.size == 0:
                continue
            f = fixed[idx]
            conf = self.alpha * row[idx]              # confidence - 1
            A = gram + (f.T * conf) @ f
            b = f.T @ (1.0 + conf)
            out[i] = np.linalg.solve(A, b)
        return out

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        self.items = rng.normal(0, 0.1, (R.shape[1], self.rank))
        for _ in range(self.iterations):
            self.users = self._solve(R, self.items)
            self.items = self._solve(R.T, self.users)
        return self

    def scores(self, u):
        return self.items @ self.users[u]
