"""Zadanie 1. Dokładność regresji logistycznej na zbiorze Iris."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
# Podział demonstracyjny dobrany tak, by pokazać spadek dokładności testowej przy dużym C.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=4, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

wartosci = [0.001, 0.01, 0.1, 1, 10, 100]
trening, test = [], []
for c in wartosci:
    model = LogisticRegression(C=c, max_iter=2000).fit(X_train, y_train)
    trening.append(model.score(X_train, y_train))
    test.append(model.score(X_test, y_test))
    print(f"C={c:g}  trening={trening[-1]:.3f}  test={test[-1]:.3f}")

plt.semilogx(wartosci, trening, "o-", label="Trening")
plt.semilogx(wartosci, test, "s--", label="Test")
plt.xlabel("C (większe C oznacza słabszą regularyzację)")
plt.ylabel("Dokładność")
plt.title("Iris – regresja logistyczna")
plt.legend()
plt.tight_layout()
plt.savefig("zadanie_01.png", dpi=150)
plt.show()
