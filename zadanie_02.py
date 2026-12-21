"""Zadanie 2. Porównanie parametrów Ridge."""

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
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

print("  alpha   R² na teście")
for alpha in [0.01, 0.1, 1, 10, 100]:
    model = Ridge(alpha=alpha).fit(X_train, y_train)
    print(f"{alpha:7g}   {model.score(X_test, y_test):.6f}")
