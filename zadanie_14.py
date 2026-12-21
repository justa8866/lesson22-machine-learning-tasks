"""Zadanie 14. Stabilność selekcji cech Lasso."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

dane = fetch_california_housing()
X, y = dane.data, dane.target
liczniki = np.zeros(X.shape[1], dtype=int)
for seed in range(100):
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train = StandardScaler().fit_transform(X_train)
    model = Lasso(alpha=0.1).fit(X_train, y_train)
    liczniki += np.abs(model.coef_) >= 1e-6

for nazwa, procent in zip(dane.feature_names, liczniki):
    status = "zawsze wybierana" if procent == 100 else "nigdy niewybierana" if procent == 0 else "zmienna"
    print(f"{nazwa:12} {procent:3}%  {status}")

plt.barh(dane.feature_names, liczniki)
plt.xlim(0, 100)
plt.xlabel("Częstość wyboru [%]")
plt.title("Lasso – 100 podziałów, alpha = 0.1")
plt.tight_layout()
plt.savefig("zadanie_14.png", dpi=150)
plt.show()
