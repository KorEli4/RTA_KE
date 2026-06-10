# API scoringowe (FastAPI). Laduje models.pkl i wystawia /signal:
# dostaje okno ostatnich cen, zwraca sygnal BUY/SELL/HOLD, ryzyko i flage anomalii.
# Uruchomienie: uvicorn api:app --host 0.0.0.0 --port 8000  (dok: /docs)

import pickle
from typing import List

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import FEATURE_NAMES, compute_features, features_to_vector

MODEL_PATH = "models.pkl"

app = FastAPI(
    title="GoldStream API",
    description="Scoring inwestycyjny dla strumienia cen zlota (sygnaly + anomalie).",
    version="1.0",
)

MODELS = {"bundle": None}                 # ladowane raz przy starcie
COUNTERS = {"total": 0, "buy": 0, "sell": 0, "anomaly": 0}


class PriceWindow(BaseModel):
    prices: List[float] = Field(
        ..., min_length=1,
        description="Lista ostatnich cen PLN/g, najnowsza na koncu",
        examples=[[519.8, 520.1, 520.4, 521.0, 520.7, 521.3, 521.9, 522.4, 521.8, 522.6]],
    )


class SignalResponse(BaseModel):
    signal: str
    risk_score: int
    risk_level: str
    is_anomaly: bool
    price: float
    features: dict
    triggered_rules: List[str]


@app.on_event("startup")
def load_models():
    try:
        with open(MODEL_PATH, "rb") as f:
            MODELS["bundle"] = pickle.load(f)
        print(f"[API] Zaladowano modele z '{MODEL_PATH}'")
    except FileNotFoundError:
        print(f"[API] Brak '{MODEL_PATH}'. Najpierw: python train_model.py")
        print("[API] Lece w trybie regulowym (bez ML).")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": MODELS["bundle"] is not None,
        "version": "1.0",
        "stats": COUNTERS,
    }


def rule_based_signal(feats: dict) -> tuple[int, list[str]]:
    # proste reguly biznesowe - daja dodatkowy score ryzyka i dzialaja tez
    # gdy nie ma jeszcze modeli ML
    score = 0
    rules = []
    if abs(feats["change_pct"]) > 1.5:
        score += 3
        rules.append(f"R1: gwaltowna zmiana {feats['change_pct']:+.2f}%")
    if feats["volatility"] > 1.0:
        score += 2
        rules.append(f"R2: wysoka zmiennosc {feats['volatility']:.2f}")
    if feats["sma_ratio"] > 1.02:
        score += 1
        rules.append("R3: cena wyraznie powyzej SMA10")
    if feats["sma_ratio"] < 0.98:
        score += 1
        rules.append("R4: cena wyraznie ponizej SMA10")
    return score, rules


@app.post("/signal", response_model=SignalResponse)
def signal(window: PriceWindow):
    COUNTERS["total"] += 1
    feats = compute_features(window.prices)
    vec = np.array([features_to_vector(feats)])

    bundle = MODELS["bundle"]
    is_anomaly = False
    sig_label = "HOLD"

    if bundle is not None:
        # anomalie i sygnal maja osobne skalery (rozne rozklady danych)
        X_iso = bundle["iso_scaler"].transform(vec)
        is_anomaly = bool(bundle["iso_forest"].predict(X_iso)[0] == -1)
        X_sig = bundle["signal_scaler"].transform(vec)
        pred = int(bundle["signal_clf"].predict(X_sig)[0])
        sig_label = bundle["labels"][pred]

    risk_score, rules = rule_based_signal(feats)
    if is_anomaly:
        risk_score += 3
        rules.append("R5: anomalia wykryta przez IsolationForest")

    # bez modelu sygnal bierzemy z trendu wg SMA
    if bundle is None:
        if feats["sma_ratio"] > 1.01:
            sig_label = "BUY"
        elif feats["sma_ratio"] < 0.99:
            sig_label = "SELL"

    risk_level = (
        "CRITICAL" if risk_score >= 6 else
        "HIGH" if risk_score >= 4 else
        "MEDIUM" if risk_score >= 2 else
        "LOW"
    )

    if sig_label == "BUY":
        COUNTERS["buy"] += 1
    elif sig_label == "SELL":
        COUNTERS["sell"] += 1
    if is_anomaly:
        COUNTERS["anomaly"] += 1

    return SignalResponse(
        signal=sig_label,
        risk_score=risk_score,
        risk_level=risk_level,
        is_anomaly=is_anomaly,
        price=feats["price"],
        features=feats,
        triggered_rules=rules,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
