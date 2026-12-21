"""Zadanie 11. Krzywe uczenia Ridge."""

import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

dane = fetch_california_housing()
X, y = dane.data, dane.target
model = make_pipeline(StandardScaler(), Ridge(alpha=1))
cv = KFold(5, shuffle=True, random_state=42)
rozmiary, trening, walidacja = learning_curve(
    model, X, y, train_sizes=[0.1, 0.3, 0.5, 0.7, 0.9],
    cv=cv, scoring="r2", shuffle=True, random_state=42
)
a, b = trening.mean(axis=1), walidacja.mean(axis=1)
print(f"Ostatni punkt: trening {a[-1]:.4f}, CV {b[-1]:.4f}")
# 0.05 jest orientacyjną granicą różnicy R².
if a[-1] - b[-1] > 0.05:
    print("Przewaga treningu sugeruje przeuczenie.")
else:
    print("Brak wyraźnego przeuczenia. Jeśli oba wyniki są zbyt niskie,")
    print("warto sprawdzić niedouczenie, porównując z modelem nieliniowym.")

plt.plot(rozmiary, a, "o-", label="Trening")
plt.plot(rozmiary, b, "s-", label="Walidacja")
plt.xlabel("Liczba próbek treningowych")
plt.ylabel("Średnie R²")
plt.title("Krzywe uczenia Ridge (alpha = 1)")
plt.legend()
plt.tight_layout()
plt.savefig("zadanie_11.png", dpi=150)
plt.show()
