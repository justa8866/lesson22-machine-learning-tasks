"""Zadanie 19. Znaczenie cech według wag i permutacji."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

dane = fetch_california_housing()
X, y = dane.data, dane.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
modele = {
    "Ridge": RidgeCV(alphas=np.logspace(-4, 4, 50), cv=5, scoring="r2"),
    "Lasso": LassoCV(cv=5, max_iter=20000),
}
nazwy = np.array(dane.feature_names)
fig, osie = plt.subplots(1, 2, figsize=(11, 5))
for ax, (nazwa, model) in zip(osie, modele.items()):
    model.fit(X_train, y_train)
    wynik = permutation_importance(model, X_test, y_test, n_repeats=10,
                                   scoring="r2", random_state=42)
    wagi = np.abs(model.coef_)
    spadek = wynik.importances_mean
    kolejnosc = np.argsort(spadek)
    print(f"\n{nazwa}, alpha={model.alpha_:.6g}")
    print("Ranking |wag|:", ", ".join(nazwy[np.argsort(-wagi)]))
    print("Ranking permutacji:", ", ".join(nazwy[kolejnosc[::-1]]))
    ax.barh(nazwy[kolejnosc], spadek[kolejnosc], xerr=wynik.importances_std[kolejnosc])
    ax.set(title=nazwa, xlabel="Średni spadek R² po permutacji")
    ax.axvline(0, color="grey", linewidth=0.8)

print("Do oceny wpływu na jakość prognoz preferuję permutację na teście.")
print("Wagi opisują model liniowy. Przy korelacji cech oba rankingi wymagają ostrożności.")
plt.tight_layout()
plt.savefig("zadanie_19.png", dpi=150)
plt.show()
