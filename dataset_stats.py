import pandas as pd
import numpy as np

df = pd.read_csv(r".\data\ML_fire_dataset.csv")

print(f"   Общая статистика:")
print(f"   Всего строк: {len(df):,}")
print(f"   Уникальных (grid_id, date): {df.groupby(['grid_id', 'date']).ngroups:,}")

print(f"\n Статистика по пожарам:")
print(f"   fire_occurred = 1: {(df['fire_occurred'] == 1).sum():,} ({(df['fire_occurred'] == 1).sum() / len(df) * 100:.2f}%)")
print(f"   fire_occurred = 0: {(df['fire_occurred'] == 0).sum():,} ({(df['fire_occurred'] == 0).sum() / len(df) * 100:.2f}%)")

print(f"\n Где есть пожары (fire_count > 0):")
print(f"   Строк с fire_count > 0: {(df['fire_count'] > 0).sum():,}")
print(f"   Среднее fire_count (где > 0): {df[df['fire_count'] > 0]['fire_count'].mean():.2f}")
print(f"   Максимальное fire_count: {df['fire_count'].max()}")

print(f"\n Баланс классов:")
print(f"   Негативные примеры (нет пожара): {(df['fire_occurred'] == 0).sum():,}")
print(f"   Позитивные примеры (есть пожар): {(df['fire_occurred'] == 1).sum():,}")
print(f"   Дисбаланс: 1 к {(df['fire_occurred'] == 0).sum() / max((df['fire_occurred'] == 1).sum(), 1):.0f}")


print("Размер и столбцы")
print(df.shape)
print(df.columns.tolist())

print("\n Проверка NaN по ключевым фичам")
key_feats = ['t2m','u10','v10','tp','mxtpr','fg10']
for c in key_feats:
    if c in df.columns:
        na = df[c].isna().mean()*100
        print(f"   {c}: {na:.2f}% NaN")

print("\n Пример строк с пожаром")
print(df[df['fire_occurred'] == 1].head(5))

import pandas as pd
import numpy as np

# -----------------------------
# Пожары
# -----------------------------
print("\n Пожары")

total_records = len(df)
fire_occurred_count = (df['fire_occurred'] == 1).sum()
fire_percent = fire_occurred_count / total_records * 100
mean_fire_count = df['fire_count'].mean()
max_fire_count = df['fire_count'].max()

print(f"Общее число записей: {total_records:,}")
print(f"Записей с fire_occurred=1: {fire_occurred_count:,}")
print(f"Процент пожаров: {fire_percent:.2f}%")
print(f"Средний fire_count: {mean_fire_count:.2f}")
print(f"Максимальный fire_count: {max_fire_count}")

# Распределение по дням/ночам
day_night_dist = df['dominant_daynight'].value_counts()
print("\nРаспределение по дням/ночам:\n", day_night_dist)

# Средняя уверенность
avg_conf_mean = df['avg_confidence'].mean()
max_conf_mean = df['max_confidence'].mean()
print(f"\nСредняя avg_confidence: {avg_conf_mean:.2f}")
print(f"Средняя max_confidence: {max_conf_mean:.2f}")

# -----------------------------
# Погода
# -----------------------------
print("\n Погода")

weather_cols = ['t2m','d2m','skt','u10','v10','cape','cin','kx','totalx',
                'cvh','cvl','tvh','tvl','lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10']

weather_stats = df[weather_cols].agg(['mean','std','min','max']).T
print("\nСредние/стд/мин/макс по метео-фичам:\n", weather_stats)

# Корреляция с fire_occurred
# для wind speed создадим новую колонку
df['wind_speed'] = np.sqrt(df['u10']**2 + df['v10']**2)
corr_cols = ['t2m','tp','cape','wind_speed']
corrs = df[corr_cols + ['fire_occurred']].corr()['fire_occurred']
print("\nКорреляция с fire_occurred:\n", corrs)

# -----------------------------
# География
# -----------------------------
print("\n География")

geo_cols = ['water_ratio','wetland_ratio','road_density']
geo_stats = df[geo_cols].agg(['mean','std','min','max']).T
print("\nРаспределения по геофичам:\n", geo_stats)

# Сравнение средних при fire=1 и fire=0
fire_geo_means = df.groupby('fire_occurred')[geo_cols].mean()
print("\nСредние значения геофич при fire_occurred=0/1:\n", fire_geo_means)

# -----------------------------
# По времени
# -----------------------------
print("\n По времени")

num_days = df['date'].nunique()
num_grids = df['grid_id'].nunique()
num_districts = df['district'].nunique()
print(f"Количество уникальных дней: {num_days}")
print(f"Количество уникальных grid_id: {num_grids}")
print(f"Количество уникальных районов: {num_districts}")

# Пожары по месяцам
df['month'] = df['date'].dt.month
fires_per_month = df[df['fire_occurred']==1].groupby('month')['fire_count'].sum()
print("\nПожары по месяцам:\n", fires_per_month)