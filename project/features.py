# Liczenie cech technicznych z okna ostatnich cen.
# Trzymam to w jednym miejscu, zeby trening i API liczyly cechy tak samo
# (inaczej model dostaje co innego na treningu, a co innego na produkcji).

from typing import List

import numpy as np

# kolejnosc cech podawanych do modelu - musi sie zgadzac miedzy treningiem a API
FEATURE_NAMES = ["change_pct", "sma_ratio", "volatility", "momentum"]

WINDOW = 10   # ile cen min. potrzeba na komplet cech


def compute_features(prices: List[float]) -> dict:
    # prices[-1] = najnowsza cena. Przy krotkim oknie uzywam bezpiecznych zer.
    p = np.asarray(prices, dtype=float)
    n = len(p)
    price = float(p[-1])

    change_pct = float((p[-1] - p[-2]) / p[-2] * 100) if n >= 2 and p[-2] else 0.0
    sma_5 = float(p[-5:].mean()) if n >= 5 else price
    sma_10 = float(p[-10:].mean()) if n >= 10 else price
    sma_ratio = float(price / sma_10) if sma_10 else 1.0

    if n >= 11:
        pct_changes = np.diff(p[-11:]) / p[-11:-1] * 100
        volatility = float(np.std(pct_changes))
    else:
        volatility = 0.0

    momentum = float((p[-1] - p[-6]) / p[-6] * 100) if n >= 6 and p[-6] else 0.0

    return {
        "price": round(price, 2),
        "change_pct": round(change_pct, 4),
        "sma_5": round(sma_5, 2),
        "sma_10": round(sma_10, 2),
        "sma_ratio": round(sma_ratio, 5),
        "volatility": round(volatility, 4),
        "momentum": round(momentum, 4),
    }


def features_to_vector(feats: dict) -> List[float]:
    # slownik cech -> wektor w ustalonej kolejnosci
    return [feats[name] for name in FEATURE_NAMES]
