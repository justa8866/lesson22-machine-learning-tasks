"""Zadanie 10. Dobór regularyzacji Ridge przez GridSearchCV."""

import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

dane = fetch_california_housing()
X, y = dane.data, dane.target
alfy = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
model = make_pipeline(StandardScaler(), Ridge())
grid = GridSearchCV(model, {"ridge__alpha": alfy}, cv=5, scoring="r2",
                    return_train_score=True)
grid.fit(X, y)
alpha = grid.best_params_["ridge__alpha"]
print(f"Najlepsze alpha: {alpha:g}, średnie R² CV: {grid.best_score_:.5f}")

plt.semilogx(alfy, grid.cv_results_["mean_train_score"], "o-", label="Trening")
plt.semilogx(alfy, grid.cv_results_["mean_test_score"], "s-", label="Walidacja")
plt.axvline(alpha, linestyle="--", color="black", label=f"Optimum: {alpha:g}")
plt.xlabel("alpha")
plt.ylabel("Średnie R²")
plt.title("Ridge – dobór alpha")
plt.legend()
plt.tight_layout()
plt.savefig("zadanie_10.png", dpi=150)
plt.show()
