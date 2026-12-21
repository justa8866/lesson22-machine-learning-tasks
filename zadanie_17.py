"""Zadanie 17. Ridge z karą za różnicę między treningiem a walidacją."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import make_scorer, r2_score

class RidgeZTreningiem(Ridge):
    """Zapamiętuje R² tylko z próbek treningowych danego podziału."""

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        self.train_r2_ = self.score(X, y)
        return self


def wynik_z_kara(y_true, y_pred, train_r2):
    test_r2 = r2_score(y_true, y_pred)
    return test_r2 - 0.5 * abs(train_r2 - test_r2)


def scoring(model, X, y):
    # make_scorer nie otrzymuje bezpośrednio danych treningowych.
    scorer = make_scorer(wynik_z_kara, train_r2=model.steps[-1][1].train_r2_)
    return scorer(model, X, y)


dane = fetch_california_housing()
X, y = dane.data, dane.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = make_pipeline(StandardScaler(), RidgeZTreningiem())
siatka = {"ridgeztreningiem__alpha": np.logspace(-4, 4, 25)}
alfy = []
for nazwa, kryterium in [("R²", "r2"), ("R² z karą", scoring)]:
    grid = GridSearchCV(model, siatka, scoring=kryterium, cv=5, error_score="raise")
    grid.fit(X_train, y_train)
    alfy.append(grid.best_params_["ridgeztreningiem__alpha"])
    test = grid.best_estimator_.score(X_test, y_test)
    print(f"{nazwa}: alpha={alfy[-1]:.6g}, kryterium CV={grid.best_score_:.6f}, test R²={test:.6f}")
print("Czy kara dała mniejsze alpha?", "Tak" if alfy[1] < alfy[0] else "Nie")
