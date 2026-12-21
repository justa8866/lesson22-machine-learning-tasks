"""Zadanie 5. Pięciokrotna walidacja krzyżowa na Wine."""

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
wyniki = cross_val_score(model, X, y, cv=5, scoring="accuracy")
for numer, wynik in enumerate(wyniki, 1):
    print(f"Podział {numer}: {wynik:.4f}")
print(f"Średnia ± odchylenie standardowe: {wyniki.mean():.4f} ± {wyniki.std():.4f}")
