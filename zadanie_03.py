"""Zadanie 3. Selekcja cech za pomocą Lasso."""

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

dane = fetch_california_housing()
X, y = dane.data, dane.target
X = StandardScaler().fit_transform(X)
model = Lasso(alpha=0.1).fit(X, y)

print("Cecha        Współczynnik   Status")
for nazwa, w in zip(dane.feature_names, model.coef_):
    status = "wyzerowana" if abs(w) < 0.001 else "aktywna"
    print(f"{nazwa:12} {w:12.6f}   {status}")
