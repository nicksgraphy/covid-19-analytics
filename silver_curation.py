from pyspark.sql import SparkSession, functions as F
import os

# ── Paths (local) ──────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
BRONZE = os.path.join(BASE, "data/bronze")
SILVER = os.path.join(BASE, "data/silver")

# ── Spark session ──────────────────────────────────────────
spark = (SparkSession.builder
    .appName("covid-silver")
    .master("local[*]")          # use all CPU cores on machine
    .getOrCreate())

spark.sparkContext.setLogLevel("WARN")  # reduce console noise

# ── 1. Load state lookup ───────────────────────────────────
# states_abv.csv: columns → abbr, name
# e.g. CA, California
states = (spark.read
    .option("header", True)
    .csv(f"{BRONZE}/static/states_abv.csv")
   #.select(
    #    F.upper(F.trim(F.col("abbr"))).alias("state_code"),
   #     F.initcap(F.col("name")).alias("state_name")
    #))

    .select(
        F.upper(F.trim(F.col("Abbreviation"))).alias("state_code"),
        F.initcap(F.col("State")).alias("state_name")
    ))

print(">>> States lookup:")
states.show(5)

# ── 2. Cases — NYT ────────────────────────────────────────
# us_states.csv columns: date, state, fips, cases, deaths
# date format: 2020-05-01
cases_raw = (spark.read
    .option("header", True)
    .csv(f"{BRONZE}/nytimes/us_states.csv"))

print(">>> Cases raw sample:")
cases_raw.show(5)

cases_std = (cases_raw
    .withColumn("full_date",      F.to_date("date"))               # string → DATE
    .withColumn("state_name_raw", F.initcap(F.col("state")))
    .join(states, states.state_name == F.col("state_name_raw"), "left")
    .withColumn("cases_cum",  F.col("cases").cast("long"))
    .withColumn("deaths_cum", F.col("deaths").cast("long"))
    .withColumn("year",  F.year("full_date"))
    .withColumn("month", F.month("full_date"))
    .withColumn("day",   F.dayofmonth("full_date"))
    .select(
        "full_date","state_code","state_name",
        "cases_cum","deaths_cum",
        "year","month","day"
    )
    .dropna(subset=["full_date","state_code"])
)

print(">>> Cases standardized sample:")
cases_std.show(5)
print(f">>> Cases row count: {cases_std.count()}")

# ── 3. Testing — COVID Tracking ───────────────────────────
# states_daily.csv columns: date(int yyyyMMdd), state, positive, negative, totalTestResults
# date format: 20200501 (integer)
tests_raw = (spark.read
    .option("header", True)
    .csv(f"{BRONZE}/covid_tracking/states_daily.csv"))

print(">>> Tests raw sample:")
tests_raw.show(5)

tests_std = (tests_raw
    .withColumn("full_date",      F.to_date(F.col("date").cast("string"), "yyyyMMdd"))  # int → DATE
    .withColumn("state_code",     F.upper(F.trim(F.col("state"))))
    .join(states.select("state_code","state_name"), "state_code", "left")
    .withColumn("tests_total_cum", F.col("totalTestResults").cast("long"))
    .withColumn("tests_pos_cum",   F.col("positive").cast("long"))
    .withColumn("tests_neg_cum",   F.col("negative").cast("long"))
    .withColumn("year",  F.year("full_date"))
    .withColumn("month", F.month("full_date"))
    .withColumn("day",   F.dayofmonth("full_date"))
    .select(
        "full_date","state_code","state_name",
        "tests_total_cum","tests_pos_cum","tests_neg_cum",
        "year","month","day"
    )
    .dropna(subset=["full_date","state_code"])
)

print(">>> Tests standardized sample:")
tests_std.show(5)
print(f">>> Tests row count: {tests_std.count()}")

# ── 4. Write Silver Parquet ───────────────────────────────
print(">>> Writing cases Silver...")
(cases_std.write
    .mode("overwrite")
    .partitionBy("state_code","year","month","day")
    .parquet(f"{SILVER}/cases_standardized"))

print(">>> Writing tests Silver...")
(tests_std.write
    .mode("overwrite")
    .partitionBy("state_code","year","month","day")
    .parquet(f"{SILVER}/testing_standardized"))

print(">>> Silver complete.")
spark.stop()