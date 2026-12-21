"""Zadanie 9. Udział L1 w ElasticNet."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import ElasticNet, Ridge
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

proporcje = [0, 0.25, 0.5, 0.75, 1.0]
wyniki, liczby = [], []
print("L1      R² test   Aktywne cechy")
for p in proporcje:
    if p == 0:
        # ElasticNet bez L1 jest równoważny Ridge. Różnica w definicji
        # funkcji celu wymaga przemnożenia alpha przez liczbę próbek.
        model = Ridge(alpha=0.1 * len(y_train))
    else:
        model = ElasticNet(alpha=0.1, l1_ratio=p, precompute=True, max_iter=5000)
    model.fit(X_train, y_train)
    wyniki.append(model.score(X_test, y_test))
    liczby.append(np.count_nonzero(np.abs(model.coef_) > 1e-6))
    print(f"{p:.2f}    {wyniki[-1]:.5f}   {liczby[-1]}")

print("Najwyższe R² na tym podziale dla l1_ratio =", proporcje[np.argmax(wyniki)])
fig, osie = plt.subplots(1, 2, figsize=(9, 4))
for ax, wartosci, tytul in zip(osie, [wyniki, liczby], ["R² na teście", "Aktywne cechy"]):
    slupki = ax.bar(list(map(str, proporcje)), wartosci)
    ax.bar_label(slupki, fmt="%.3g")
    ax.margins(y=0.15)
    ax.set(xlabel="l1_ratio", title=tytul)
plt.tight_layout()
plt.savefig("zadanie_09.png", dpi=150)
plt.show()
