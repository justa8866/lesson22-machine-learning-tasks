"""Zadanie 8. Selekcja cech przez LassoCV."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

dane = fetch_california_housing()
X, y = dane.data, dane.target
X = StandardScaler().fit_transform(X)
model = LassoCV(cv=5, max_iter=20000).fit(X, y)
aktywne = np.abs(model.coef_) >= 1e-6

print(f"Optymalne alpha: {model.alpha_:.7g}")
print("Wyzerowane:", (~aktywne).sum())
print("Aktywne:", aktywne.sum())
print("Nazwy:", ", ".join(np.array(dane.feature_names)[aktywne]))
