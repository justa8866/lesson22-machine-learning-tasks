"""Zadanie 7. Dobór alpha przez RidgeCV."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

dane = fetch_california_housing()
X, y = dane.data, dane.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RidgeCV(alphas=np.logspace(-4, 4, 100), cv=5, scoring="r2")
model.fit(X_train, y_train)
print(f"Optymalne alpha: {model.alpha_:.7g}")
print(f"Testowe R²: {model.score(X_test, y_test):.6f}")
