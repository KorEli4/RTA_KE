# Konsument cen + alerter.
# Czyta strumien z 'gold_prices', trzyma okno ostatnich cen, pyta API o ocene
# i jesli cos sie dzieje (anomalia albo mocny sygnal) - wrzuca alert do 'alerts'.

import json
import os
from collections import deque
from datetime import datetime

import requests
from kafka import KafkaConsumer, KafkaProducer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "broker:9092")
GOLD_TOPIC = os.getenv("GOLD_TOPIC", "gold_prices")
ALERT_TOPIC = os.getenv("ALERT_TOPIC", "alerts")
API_URL = os.getenv("API_URL", "http://localhost:8000/signal")
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "15"))
# Po wyslaniu alertu wyciszamy kolejne na tyle tickow - jedno zdarzenie = jeden alert,
# zamiast kilkunastu (okno przez ~15 tickow "pamieta" ten sam skok).
COOLDOWN = int(os.getenv("ALERT_COOLDOWN", "15"))


def main():
    consumer = KafkaConsumer(
        GOLD_TOPIC,
        bootstrap_servers=BOOTSTRAP,
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
        group_id="gold-alerter",
        auto_offset_reset="latest",
    )
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    prices = deque(maxlen=WINDOW_SIZE)
    n_msg = 0
    n_alerts = 0
    last_alert = -COOLDOWN   # kiedy ostatnio poszedl alert (w tickach)

    print(f"[Alerter] Nasluchuje '{GOLD_TOPIC}', API={API_URL}")
    print(f"[Alerter] Alerty -> temat '{ALERT_TOPIC}'\n")

    try:
        for message in consumer:
            tick = message.value
            prices.append(tick["price"])
            n_msg += 1

            # zanim okno sie zapelni, cechy nie maja sensu
            if len(prices) < WINDOW_SIZE:
                continue

            try:
                resp = requests.post(API_URL, json={"prices": list(prices)}, timeout=3)
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:
                print(f"[Alerter] Blad API ({e}) — pomijam tick {tick['tick_id']}")
                continue

            strong = result["signal"] in ("BUY", "SELL") and \
                result["risk_level"] in ("HIGH", "CRITICAL")

            if result["is_anomaly"] or strong:
                # cooldown - nie spamujemy tym samym zdarzeniem
                if n_msg - last_alert < COOLDOWN:
                    continue
                last_alert = n_msg
                n_alerts += 1
                alert = {
                    "tick_id": tick["tick_id"],
                    "price": result["price"],
                    "signal": result["signal"],
                    "risk_level": result["risk_level"],
                    "risk_score": result["risk_score"],
                    "is_anomaly": result["is_anomaly"],
                    "rules": result["triggered_rules"],
                    "timestamp": datetime.now().isoformat(),
                }
                producer.send(ALERT_TOPIC, value=alert)
                kind = "ANOMALIA" if result["is_anomaly"] else "SYGNAL"
                print(
                    f"ALERT [{kind}] {alert['tick_id']} | {alert['price']:.2f} PLN/g | "
                    f"{alert['signal']} | ryzyko={alert['risk_level']} "
                    f"({alert['risk_score']}) | {alert['rules']}"
                )

            if n_msg % 20 == 0:
                print(f"[Alerter] Przetworzono {n_msg} tickow, wyslano {n_alerts} alertow")
    except KeyboardInterrupt:
        print(f"\n[Alerter] Stop. Tickow: {n_msg}, alertow: {n_alerts}")
    finally:
        producer.flush()
        producer.close()
        consumer.close()


if __name__ == "__main__":
    main()
