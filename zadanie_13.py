"""Zadanie 13. Regresja Ridge w NumPy."""

import numpy as np
from sklearn.linear_model import Ridge

def ridge_numpy(X, y, alpha):
    """Wyraz wolny nie podlega regularyzacji."""
    X0 = X - X.mean(axis=0)
    y0 = y - y.mean()
    # Rozwiązujemy układ zamiast jawnie odwracać macierz.
    A = X0.T @ X0 + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, X0.T @ y0)
    return w, y.mean() - X.mean(axis=0) @ w


rng = np.random.default_rng(42)
X = rng.normal(size=(500, 5))
y = 3 + X @ np.array([1, 2, -4, 0, 5]) + rng.normal(size=500)
alpha = 1.0
w, b = ridge_numpy(X, y, alpha)
model = Ridge(alpha=alpha).fit(X, y)
print("NumPy:  ", w, "wyraz wolny:", b)
print("sklearn:", model.coef_, "wyraz wolny:", model.intercept_)
blad = max(np.max(np.abs(w - model.coef_)), abs(b - model.intercept_))
print(f"Maksymalna różnica: {blad:.3e}")
assert blad < 1e-6
