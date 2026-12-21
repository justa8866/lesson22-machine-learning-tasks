"""Zadanie 12. Porównanie regularyzacji na dwóch zbiorach."""

import numpy as np
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

zbiory = {
    "California Housing": fetch_california_housing(return_X_y=True),
    "Dane sztuczne": make_regression(
        n_samples=500, n_features=20, n_informative=10, noise=10.0, random_state=42
    ),
}
for nazwa, (X, y) in zbiory.items():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    modele = {
        "Ridge": RidgeCV(alphas=np.logspace(-4, 4, 50), cv=5, scoring="r2"),
        "Lasso": LassoCV(cv=5, max_iter=20000),
        "ElasticNet": ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 0.99], cv=5, max_iter=20000),
    }
    wyniki = {}
    print("\n", nazwa)
    print("Model          alpha    L1      R² test   Aktywne")
    for klucz, model in modele.items():
        model.fit(X_train, y_train)
        wyniki[klucz] = model.score(X_test, y_test)
        liczba = np.sum(np.abs(model.coef_) >= 1e-6)
        udzial = getattr(model, "l1_ratio_", "-")
        print(f"{klucz:11} {model.alpha_:9.4g} {udzial!s:6} {wyniki[klucz]:.6f}  {liczba}")
    print("Najwyższe R² na teście:", max(wyniki, key=wyniki.get))
print("L1 pozwala odrzucić część szumu wśród 10 nieinformatywnych cech.")
print("Sama liczba aktywnych cech nie dowodzi, że wybrano właściwe zmienne.")
