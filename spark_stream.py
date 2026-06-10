# Przetwarzanie strumienia w Spark Structured Streaming.
# Czyta 'gold_prices' z Kafki, rozpakowuje JSON i liczy w oknach czasowych
# swiece OHLC + zmiennosc. Watermark ogarnia spoznione zdarzenia.
#
# Uruchomienie (Kafka Scala 2.12, Spark 3.5):
#   spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 spark_stream.py

import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_timestamp, window,
    count, avg, min as _min, max as _max, stddev, first, last, round as _round,
)
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, BooleanType

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "broker:9092")
TOPIC = os.getenv("GOLD_TOPIC", "gold_prices")
WINDOW_DURATION = os.getenv("WINDOW_DURATION", "1 minute")
WATERMARK = os.getenv("WATERMARK", "10 seconds")

# schemat musi pasowac do ticku z producer.py
tick_schema = StructType([
    StructField("tick_id", StringType()),
    StructField("price", DoubleType()),
    StructField("change", DoubleType()),
    StructField("change_pct", DoubleType()),
    StructField("volume", DoubleType()),
    StructField("is_anomaly", BooleanType()),
    StructField("timestamp", StringType()),
])


def main():
    spark = (
        SparkSession.builder
        .appName("GoldStream-Spark")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print(f"[Spark {spark.version}] Czytam temat '{TOPIC}' z {BOOTSTRAP}")

    kafka_raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", BOOTSTRAP)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )

    # value przychodzi jako bajty -> string -> JSON -> plaskie kolumny
    df = (
        kafka_raw
        .select(from_json(col("value").cast("string"), tick_schema).alias("t"))
        .select("t.*")
        .withColumn("event_time", to_timestamp("timestamp"))
    )

    # swieca OHLC + zmiennosc w oknie
    candles = (
        df
        .withWatermark("event_time", WATERMARK)
        .groupBy(window("event_time", WINDOW_DURATION))
        .agg(
            count("tick_id").alias("ticks"),
            _round(first("price"), 2).alias("open"),
            _round(_max("price"), 2).alias("high"),
            _round(_min("price"), 2).alias("low"),
            _round(last("price"), 2).alias("close"),
            _round(avg("price"), 2).alias("avg"),
            _round(stddev("change_pct"), 4).alias("volatility"),
        )
        .select(
            col("window.start").alias("od"),
            col("window.end").alias("do"),
            "ticks", "open", "high", "low", "close", "avg", "volatility",
        )
        .orderBy("od")
    )

    query = (
        candles.writeStream
        .format("console")
        .outputMode("complete")
        .option("truncate", False)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
