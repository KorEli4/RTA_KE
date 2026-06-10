# Producent cen zlota -> Kafka.
# Bierze realna cene z NBP jako punkt startowy i dalej "dorysowuje" ruch ceny
# bladzeniem losowym (co sekunde jeden tick). Czasem celowo wrzuca skok, zeby
# bylo co wykrywac po stronie modelu.

import json
import os
import random
import time
from datetime import datetime

import requests
from kafka import KafkaProducer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "broker:9092")
TOPIC = os.getenv("GOLD_TOPIC", "gold_prices")
NBP_URL = "http://api.nbp.pl/api/cenyzlota?format=json"
INTERVAL = float(os.getenv("TICK_INTERVAL", "1.0"))
ANOMALY_PROB = float(os.getenv("ANOMALY_PROB", "0.03"))


def get_base_price(default: float = 520.0) -> float:
    # aktualna cena z NBP; jak nie ma neta to lecimy z domyslna
    try:
        resp = requests.get(NBP_URL, timeout=5)
        resp.raise_for_status()
        price = float(resp.json()[0]["cena"])
        print(f"[NBP] Cena bazowa zlota: {price:.2f} PLN/g")
        return price
    except Exception as e:
        print(f"[NBP] Blad pobierania ({e}). Uzywam ceny domyslnej {default} PLN/g")
        return default


def make_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
    )


def generate_tick(prev_price: float, tick_no: int) -> dict:
    is_anomaly = random.random() < ANOMALY_PROB
    if is_anomaly:
        # skok +/- 1.5% do 4%
        shock = random.uniform(0.015, 0.04) * random.choice([-1, 1])
        new_price = prev_price * (1 + shock)
    else:
        # normalny szum +/- 0.3%
        drift = random.uniform(-0.003, 0.003)
        new_price = prev_price * (1 + drift)

    new_price = round(new_price, 2)
    change = round(new_price - prev_price, 2)
    change_pct = round((change / prev_price) * 100, 4) if prev_price else 0.0

    return {
        "tick_id": f"GT{tick_no:06d}",
        "price": new_price,
        "change": change,
        "change_pct": change_pct,
        "volume": round(random.uniform(1.0, 50.0), 2),
        "is_anomaly": is_anomaly,
        "timestamp": datetime.now().isoformat(),
    }


def main():
    print(f"[GoldStream] Producent startuje -> {BOOTSTRAP}, temat '{TOPIC}'")
    producer = make_producer()
    price = get_base_price()
    tick_no = 0

    try:
        while True:
            tick_no += 1
            tick = generate_tick(price, tick_no)
            price = tick["price"]   # cena pelza dalej od ostatniej wartosci

            # ten sam klucz -> wszystko laduje do jednej partycji, kolejnosc zachowana
            producer.send(TOPIC, key="XAU", value=tick)

            flag = " <-- ANOMALIA" if tick["is_anomaly"] else ""
            print(
                f"{tick['tick_id']} | {tick['price']:>8.2f} PLN/g | "
                f"{tick['change_pct']:+.3f}%{flag}"
            )
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        print("\n[GoldStream] Zatrzymano producenta.")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()
