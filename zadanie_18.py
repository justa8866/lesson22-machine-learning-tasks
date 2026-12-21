"""Zadanie 18. Bayesian Ridge i RidgeCV – porównanie predykcji."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import BayesianRidge, RidgeCV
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

bayes = BayesianRidge().fit(X_train, y_train)
ridge = RidgeCV(alphas=np.logspace(-4, 4, 50), cv=5, scoring="r2").fit(X_train, y_train)
print(f"R² Bayesian Ridge: {bayes.score(X_test, y_test):.6f}")
print(f"R² RidgeCV: {ridge.score(X_test, y_test):.6f}, alpha: {ridge.alpha_:.5g}")
print("Cecha          Bayes      RidgeCV")
for nazwa, a, b in zip(dane.feature_names, bayes.coef_, ridge.coef_):
    print(f"{nazwa:12} {a:10.5f} {b:10.5f}")

# Przybliżony przedział predykcji dla nowej obserwacji.
pred, std = bayes.predict(X_test, return_std=True)
dol, gora = pred - 1.96 * std, pred + 1.96 * std
print(f"Pokrycie przedziałów 95%: {np.mean((y_test >= dol) & (y_test <= gora)):.2%}")
print("RidgeCV zwraca prognozę punktową bez odchylenia predykcji.")
idx = np.argsort(pred[:40])
x = np.arange(len(idx))
plt.figure(figsize=(9, 5))
plt.fill_between(x, dol[idx], gora[idx], alpha=0.2, label="95% przedział predykcji")
plt.plot(x, pred[idx], label="Bayesian Ridge")
plt.plot(x, ridge.predict(X_test[idx]), "--", label="RidgeCV")
plt.scatter(x, y_test[idx], s=15, color="black", label="Obserwacje")
plt.xlabel("40 obserwacji uporządkowanych według prognozy Bayesa")
plt.ylabel("Mediana wartości domu [100 tys. USD]")
plt.legend()
plt.tight_layout()
plt.savefig("zadanie_18.png", dpi=150)
plt.show()
