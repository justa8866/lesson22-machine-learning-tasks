"""Zadanie 16. Ścieżka Lasso w 20 krokach."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

dane = fetch_california_housing()
X, y = dane.data, dane.target
X = StandardScaler().fit_transform(X)
alfy = np.logspace(-3, 1, 20)
wagi = [Lasso(alpha=a, max_iter=20000).fit(X, y).coef_ for a in alfy]
granica = 1.15 * np.max(np.abs(wagi))

for i, (alpha, w) in enumerate(zip(alfy, wagi), 1):
    aktywne = np.abs(w) >= 1e-6
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(dane.feature_names, w, color=np.where(w < 0, "coral", "teal"))
    ax.axvline(0, color="grey", linewidth=0.8)
    for j in np.flatnonzero(~aktywne):
        ax.text(0.02 * granica, j, "0", va="center")
    ax.set_xlim(-granica, granica)
    ax.set_xlabel("Współczynnik Lasso")
    ax.set_title(f"Krok {i}/20 • alpha = {alpha:.4g} • aktywne cechy: {aktywne.sum()}")
    fig.tight_layout()
    fig.savefig(f"zadanie_16_{i:02}.png", dpi=150)
    plt.close(fig)
print("Zapisano 20 wykresów w bieżącym katalogu.")
