"""Zadanie 15. Zagnieżdżona walidacja krzyżowa ElasticNet."""

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

dane = fetch_california_housing()
X, y = dane.data, dane.target
model = make_pipeline(StandardScaler(), ElasticNet(max_iter=20000))
siatka = {"elasticnet__alpha": [0.001, 0.01, 0.1, 1],
          "elasticnet__l1_ratio": [0.1, 0.5, 0.9]}
cv = KFold(5, shuffle=True, random_state=42)
wewnetrzna = GridSearchCV(model, siatka, cv=3, scoring="r2")
wyniki = cross_val_score(wewnetrzna, X, y, cv=cv, scoring="r2")
prosta = GridSearchCV(model, siatka, cv=cv, scoring="r2").fit(X, y)

print("Zewnętrzne R²:", wyniki)
print(f"Nested CV: {wyniki.mean():.6f}, zwykłe CV: {prosta.best_score_:.6f}")
print("Czy nested CV daje niższą ocenę?", "Tak" if wyniki.mean() < prosta.best_score_ else "Nie")
print("W nested CV zewnętrzne próbki nie uczestniczą w doborze parametrów.")
