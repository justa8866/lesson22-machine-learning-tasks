"""Zadanie 20. Cechy wielomianowe i regularyzacja ElasticNet."""

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

dane = fetch_california_housing()
X, y = dane.data, dane.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("skala", StandardScaler()),
    ("reg", ElasticNet(max_iter=30000, precompute=True)),
])
siatka = {
    "poly__degree": [1, 2, 3],
    "skala__with_std": [True],  # Każdy stopień wymaga porównywalnej skali.
    "reg__alpha": [0.001, 0.01, 0.1, 1.0],
    "reg__l1_ratio": [0.2, 0.5, 0.8],
}
cv = KFold(3, shuffle=True, random_state=42)
grid = GridSearchCV(model, siatka, cv=cv, scoring="r2", return_train_score=True)
grid.fit(X_train, y_train)
wyniki = grid.cv_results_
parametry = wyniki["params"]
oceny = wyniki["mean_test_score"]
alfy = []
print("Stopień    alpha   L1     R² CV    Luka train-CV   Zysk nad min. alpha")
for d in [1, 2, 3]:
    indeksy = [i for i, p in enumerate(parametry) if p["poly__degree"] == d]
    k = max(indeksy, key=lambda i: oceny[i])
    slaba = max(oceny[i] for i in indeksy if parametry[i]["reg__alpha"] == 0.001)
    luka = wyniki["mean_train_score"][k] - oceny[k]
    alfy.append(parametry[k]["reg__alpha"])
    l1 = parametry[k]["reg__l1_ratio"]
    print(f"{d:5} {alfy[-1]:10g} {l1:5g} {oceny[k]:9.5f} {luka:12.5f} {oceny[k]-slaba:16.5f}")

print("Najlepsze parametry:", grid.best_params_)
print(f"R² na zbiorze testowym: {grid.score(X_test, y_test):.5f}")
print("Optymalne alpha dla kolejnych stopni:", alfy)
print("Wyższy stopień tworzy więcej skorelowanych cech i zwiększa ryzyko przeuczenia.")
print("O korzyści z silniejszej kary świadczy zysk R² CV nad najsłabszą karą.")
print("Optymalne alpha nie musi rosnąć, zwłaszcza gdy zmienia się też udział L1.")
