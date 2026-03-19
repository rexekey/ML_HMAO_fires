import pandas as pd

# Читаем архив NASA (берём только дату)
df = pd.read_csv(
    "fires_proceed_data/fire_archive_simple.csv",
    usecols=["acq_date"],        # в файле колонка называется acqdate
    parse_dates=["acq_date"]
)

# Считаем, в какие дни были пожары
fires_by_day = (
    df.groupby("acq_date")
    .size()
    .rename("fires_count")
    .reset_index()
)

# Строим полный календарь от первой до последней даты в архиве
start_date = pd.Timestamp("2001-04-07")
end_date = fires_by_day["acq_date"].max()

all_days = (
    pd.DataFrame({"acq_date": pd.date_range(start=start_date, end=end_date, freq="D")})
)

# Ставим бинарный таргет
daily = (
    all_days
    .merge(fires_by_day, on="acq_date", how="left")
    .fillna({"fires_count": 0})
)

daily["fire_day"] = (daily["fires_count"] > 0).astype(int)

# Сохраняем результат
daily_out = daily[["acq_date", "fire_day"]].rename(columns={"acq_date": "date"})
daily_out.to_csv("fires_proceed_data/daily_fire_flags.csv", index=False)
print(f"Файл сохранён: fires_proceed_data/daily_fire_flags.csv")