"""Zadanie 4. Ścieżka regularyzacji Ridge."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

dane = load_iris()
X = StandardScaler().fit_transform(dane.data)
y = dane.target.astype(float)
alfy = np.logspace(-3, 3, 50)
wagi = np.array([Ridge(alpha=a).fit(X, y).coef_ for a in alfy])

for nazwa, w in zip(dane.feature_names, wagi.T):
    plt.semilogx(alfy, w, label=nazwa)
plt.axhline(0, color="grey", linewidth=0.7)
plt.xlabel("alpha")
plt.ylabel("Współczynnik")
plt.title("Iris – ścieżka regularyzacji Ridge")
plt.legend()
plt.tight_layout()
plt.savefig("zadanie_04.png", dpi=150)
plt.show()
