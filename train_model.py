# Trening modeli (offline, raz). Pobieram historie cen z NBP i ucze dwa modele:
#  - IsolationForest -> wykrywanie anomalii (bez etykiet),
#  - RandomForest    -> sygnal BUY/SELL/HOLD (etykieta z przyszlego zwrotu).
# Wszystko leci do models.pkl, ktore potem laduje API.

import pickle
import random

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, compute_features, features_to_vector

NBP_HISTORY_URL = "http://api.nbp.pl/api/cenyzlota/last/255?format=json"
SIGNAL_THRESHOLD = 0.3   # prog zwrotu % na etykiete BUY/SELL
MODEL_PATH = "models.pkl"
TICK_WINDOW = 15         # rozmiar okna jak w consumer_alerts.py

LABELS = {-1: "SELL", 0: "HOLD", 1: "BUY"}


def fetch_history() -> pd.DataFrame:
    print("[NBP] Pobieram historie cen zlota...")
    resp = requests.get(NBP_HISTORY_URL, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    df = pd.DataFrame(data).rename(columns={"cena": "price", "data": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[NBP] Pobrano {len(df)} dziennych notowan "
          f"({df['date'].min().date()} -> {df['date'].max().date()})")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # te same cechy co w features.py, tylko policzone wektorowo na calej historii
    df = df.copy()
    df["change_pct"] = df["price"].pct_change() * 100
    df["sma_5"] = df["price"].rolling(5).mean()
    df["sma_10"] = df["price"].rolling(10).mean()
    df["sma_ratio"] = df["price"] / df["sma_10"]
    df["volatility"] = df["change_pct"].rolling(10).std()
    df["momentum"] = (df["price"] - df["price"].shift(5)) / df["price"].shift(5) * 100

    # etykieta = czy NASTEPNEGO dnia cena urosla/spadla o wiecej niz prog
    future_ret = df["price"].shift(-1) / df["price"] - 1
    df["signal"] = np.where(
        future_ret * 100 > SIGNAL_THRESHOLD, 1,
        np.where(future_ret * 100 < -SIGNAL_THRESHOLD, -1, 0),
    )
    return df.dropna().reset_index(drop=True)


def simulate_normal_ticks(n: int, base: float, seed: int = 42) -> list:
    # symulacja "normalnego" strumienia jak w producer.py, ale bez anomalii.
    # Dzieki temu detektor anomalii uczy sie na danych zblizonych do tego,
    # co realnie zobaczy online (a nie na danych dziennych z NBP).
    rng = random.Random(seed)
    prices = [base]
    for _ in range(n):
        prices.append(round(prices[-1] * (1 + rng.uniform(-0.003, 0.003)), 2))
    return prices


def build_tick_feature_matrix(prices: list) -> np.ndarray:
    rows = [
        features_to_vector(compute_features(prices[i - TICK_WINDOW:i]))
        for i in range(TICK_WINDOW, len(prices))
    ]
    return np.array(rows)


def main():
    df = fetch_history()
    df = build_features(df)
    print(f"[DATA] Probek po inzynierii cech: {len(df)}")

    # --- sygnal BUY/SELL/HOLD na danych dziennych ---
    X = df[FEATURE_NAMES].values
    y = df["signal"].values
    signal_scaler = StandardScaler().fit(X)
    X_scaled = signal_scaler.transform(X)

    print("\n[ML] Trening RandomForestClassifier (sygnal inwestycyjny)...")
    print("[DATA] Rozklad etykiet:",
          {LABELS[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))})
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_tr, y_tr)
    print(f"[ML] Dokladnosc sygnalu na zbiorze testowym: {clf.score(X_te, y_te):.3f}")
    print(classification_report(
        y_te, clf.predict(X_te),
        labels=[-1, 0, 1], target_names=["SELL", "HOLD", "BUY"], zero_division=0,
    ))

    # --- anomalie na symulowanym strumieniu intraday (osobny skaler!) ---
    print("[ML] Trening IsolationForest (anomalie) na symulowanym strumieniu intraday...")
    base_price = float(df["price"].iloc[-1])
    tick_series = simulate_normal_ticks(4000, base=base_price)
    X_ticks = build_tick_feature_matrix(tick_series)
    iso_scaler = StandardScaler().fit(X_ticks)
    iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=42)
    iso.fit(iso_scaler.transform(X_ticks))
    n_anom = int((iso.predict(iso_scaler.transform(X_ticks)) == -1).sum())
    print(f"[ML] IsolationForest: {n_anom}/{len(X_ticks)} anomalii na danych 'normalnych' "
          f"(oczekiwane ~2%)")

    bundle = {
        "iso_forest": iso,
        "iso_scaler": iso_scaler,
        "signal_clf": clf,
        "signal_scaler": signal_scaler,
        "feature_names": FEATURE_NAMES,
        "labels": LABELS,
        "signal_threshold": SIGNAL_THRESHOLD,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[OK] Modele zapisane do '{MODEL_PATH}'")


if __name__ == "__main__":
    main()
