"""Zadanie 6. Porównanie KFold i StratifiedKFold."""

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
zwykly = KFold(n_splits=5, shuffle=True, random_state=42)
warstwowy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

a = cross_val_score(model, X, y, cv=zwykly, scoring="accuracy").mean()
b = cross_val_score(model, X, y, cv=warstwowy, scoring="accuracy").mean()
print(f"KFold: {a:.4f}, StratifiedKFold: {b:.4f}")
print(f"Zmiana po stratyfikacji: {100 * (b - a):+.2f} p.p.")
print("Stratyfikacja zachowuje proporcje klas w podziałach. Nie gwarantuje wyższej dokładności.")
