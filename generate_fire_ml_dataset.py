import xarray as xr
import geopandas as gpd
import pandas as pd
from tqdm import tqdm
import glob
from shapely.geometry import Point

# -----------------------------
# Загружаем все .nc файлы
# -----------------------------
print("Загрузка ERA5 данных...")

instant_files = sorted(glob.glob(r".\data\weather\*stepType-instant.nc"))
accum_files = sorted(glob.glob(r".\data\weather\*stepType-accum.nc"))
max_files = sorted(glob.glob(r".\data\weather\*stepType-max.nc"))

print(f"   instant: {len(instant_files)} файлов")
print(f"   accum: {len(accum_files)} файлов")
print(f"   max: {len(max_files)} файлов")

# Открываем каждый тип отдельно
ds_instant = xr.open_mfdataset(instant_files, combine='by_coords', parallel=True)
ds_accum = xr.open_mfdataset(accum_files, combine='by_coords', parallel=True)
ds_max = xr.open_mfdataset(max_files, combine='by_coords', parallel=True)

# Объединяем в один датасет
ds = xr.merge([ds_instant, ds_accum, ds_max])

print(f"Диапазон дат: {pd.Timestamp(ds.valid_time.values.min())} - {pd.Timestamp(ds.valid_time.values.max())}")
print(f"Переменные: {list(ds.data_vars)}")

# -----------------------------
# Загружаем сетку
# -----------------------------
print("\n Загрузка сетки...")
grid = gpd.read_file(r".\data\hmao_25km_grid_wgs84.geojson")

if 'centroid_lat' not in grid.columns:
    grid['centroid_lat'] = grid.centroid.y
    grid['centroid_lon'] = grid.centroid.x

# Создаём grid_id
if 'grid_id' not in grid.columns:
    grid['grid_id'] = grid['row'] * 1000 + grid['col']

print(f"   Ячеек сетки: {len(grid)}")
print(f"   Уникальных grid_id: {grid['grid_id'].nunique()}")


# -----------------------------
# Расчёт доли воды и болот в клетке
# -----------------------------
import geopandas as gpd

print("\n Расчёт доли воды и болот в клетке...")

WATER_PATH = r".\raw_data\gis_osm_water_a_free_1.shp"
water = gpd.read_file(WATER_PATH)

# Фильтрация
water_clean = water[water['fclass'].isin(['water', 'riverbank', 'reservoir'])].copy()
wetlands = water[water['fclass'] == 'wetland'].copy()

# Переводим всё в метры
target_crs = "EPSG:32642"

grid_m = grid.to_crs(target_crs)
water_clean_m = water_clean.to_crs(target_crs)
wetlands_m = wetlands.to_crs(target_crs)

# Площадь клетки
grid_m["cell_area_m2"] = grid_m.geometry.area

# Пересечение с водой
print("   → пересечение с водой...")
water_intersection = gpd.overlay(
    grid_m[['grid_id', 'geometry']],
    water_clean_m[['geometry']],
    how='intersection'
)

water_intersection["water_area"] = water_intersection.geometry.area

water_area_sum = (
    water_intersection
    .groupby("grid_id")["water_area"]
    .sum()
    .reset_index()
)

# Пересечение с болотами
print("   → пересечение с болотами...")
wetland_intersection = gpd.overlay(
    grid_m[['grid_id', 'geometry']],
    wetlands_m[['geometry']],
    how='intersection'
)

wetland_intersection["wetland_area"] = wetland_intersection.geometry.area

wetland_area_sum = (
    wetland_intersection
    .groupby("grid_id")["wetland_area"]
    .sum()
    .reset_index()
)

# Мержим обратно
grid_m = grid_m.merge(water_area_sum, on="grid_id", how="left")
grid_m = grid_m.merge(wetland_area_sum, on="grid_id", how="left")

grid_m["water_area"] = grid_m["water_area"].fillna(0)
grid_m["wetland_area"] = grid_m["wetland_area"].fillna(0)

# Считаем доли
grid_m["water_ratio"] = grid_m["water_area"] / grid_m["cell_area_m2"]
grid_m["wetland_ratio"] = grid_m["wetland_area"] / grid_m["cell_area_m2"]

# Возвращаем в WGS84
grid = grid_m.to_crs("EPSG:4326")

print("water_ratio и wetland_ratio добавлены.")
print(grid[["water_ratio", "wetland_ratio"]].describe())

print("\nДоля ячеек с water_ratio > 0.3:",
      (grid["water_ratio"] > 0.3).mean())

# -----------------------------
# РАСЧЁТ ПЛОТНОСТИ ДОРОГ 
# -----------------------------
import geopandas as gpd
import numpy as np

print("\n Расчёт плотности дорог...")

ROADS_PATH = r".\raw_data\gis_osm_roads_free_1.shp"

# Загружаем дороги
roads = gpd.read_file(ROADS_PATH)
print(f"CRS дорог: {roads.crs}")
print(f"Количество дорог: {len(roads)}")

# Переводим все в метры (UTM / Web Mercator)
target_crs = "EPSG:3857"
roads_m = roads.to_crs(target_crs)
grid_m = grid.to_crs(target_crs)
print(f"CRS сетки после перевода: {grid_m.crs}")
print(f"CRS дорог после перевода: {roads_m.crs}")

# Обрезаем дороги по bounding box сетки (ускоряет)
minx, miny, maxx, maxy = grid_m.total_bounds
roads_m = roads_m.cx[minx:maxx, miny:maxy]
print(f"Дороги после обрезки bbox: {len(roads_m)}")

# Для каждой ячейки считаем суммарную длину дорог внутри полигона
road_lengths = []

from tqdm import tqdm
for i, cell in tqdm(grid_m.iterrows(), total=len(grid_m), desc="Ячейки"):
    clipped = gpd.clip(roads_m, cell.geometry)  # отрезаем линии по ячейке
    total_len = clipped.geometry.length.sum() if len(clipped) > 0 else 0
    road_lengths.append(total_len)

grid_m["road_length_m"] = road_lengths
grid_m["cell_area_m2"] = grid_m.geometry.area

# Плотность дорог: км на км²
grid_m["road_density"] = (grid_m["road_length_m"] / 1000) / (grid_m["cell_area_m2"] / 1_000_000)

print(" Плотность дорог добавлена")
print(grid_m["road_density"].describe())

# Возвращаем сетку в исходный CRS WGS84
grid = grid_m.to_crs("EPSG:4326")


# -----------------------------
# Привязка погоды к ячейкам
# -----------------------------
print("\n⚡ Привязка погодных данных к центроидам ячеек...")

print("   Загрузка данных в память...")
ds = ds.load()

# Извлекаем все центроиды сразу
lats = grid['centroid_lat'].values
lons = grid['centroid_lon'].values
grid_ids = grid['grid_id'].values

all_records = []

# Интерполяция сразу для всех точек (векторизованно)
print("   Интерполяция для всех ячеек...")
for i in tqdm(range(len(grid)), desc="Ячейки"):
    # sel с nearest быстрее, чем interp
    cell_ds = ds.sel(latitude=lats[i], longitude=lons[i], method='nearest')
    cell_df = cell_ds.to_dataframe().reset_index()
    cell_df['grid_id'] = grid_ids[i]
    all_records.append(cell_df)

# Объединяем все ячейки
weather_df = pd.concat(all_records, ignore_index=True)
# Переименовываем valid_time -> date и нормализуем (только дата без времени)
weather_df['date'] = pd.to_datetime(weather_df['valid_time']).dt.normalize()

# Удаляем служебные колонки
cols_to_drop = ['valid_time', 'number', 'expver']
weather_df = weather_df.drop(columns=[c for c in cols_to_drop if c in weather_df.columns])

print(f"\n⏱ До агрегации: {len(weather_df):,} строк")

# Агрегация погоды по (grid_id, date)
agg_dict = {
    't2m': 'mean',
    'd2m': 'mean',
    'skt': 'mean',
    'u10': 'mean',
    'v10': 'mean',
    'cape': 'mean',
    'cin': 'mean',
    'kx': 'mean',
    'totalx': 'mean',
    'cvh': 'mean',
    'cvl': 'mean',
    'tvh': 'mean',
    'tvl': 'mean',
    'lai_hv': 'mean',
    'lai_lv': 'mean',
    'cl': 'mean',
    'latitude': 'first',   # координаты фиксированы для ячейки
    'longitude': 'first',
    'tp': 'sum',           # осадки суммой за день
    'cp': 'sum',
    'lsp': 'sum',
    'mxtpr': 'max',        # максимум за день
    'fg10': 'max'
}

print("\n Агрегация погоды по дням...")
weather_df = (
    weather_df
    .groupby(['grid_id', 'date'], as_index=False)
    .agg(agg_dict)
)

print(f" После агрегации: {len(weather_df):,} строк")
print(f"   Уникальных (grid_id, date): {weather_df.groupby(['grid_id','date']).ngroups:,}")

# -----------------------------
# Загружаем данные о пожарах
# -----------------------------
print("\n Загрузка данных о пожарах...")
fires_df = pd.read_csv(r".\data\fire_dataset_archive_2001_2025.csv", low_memory=False)
fires_df['date'] = pd.to_datetime(fires_df['date']).dt.normalize()

print(f"   Пожаров: {len(fires_df)} строк")
print(f"   Диапазон дат: {fires_df['date'].min()} - {fires_df['date'].max()}")
print("\n Проверка grid_id:")
print(f"fires_df grid_id примеры: {sorted(fires_df['grid_id'].unique())[:10]}")
print(f"weather_df grid_id примеры: {sorted(weather_df['grid_id'].unique())[:10]}")

# Проверяем формулу grid_id
print(f"\nfires_df: первая строка col={fires_df.iloc[0]['col']}, row={fires_df.iloc[0]['row']}, grid_id={fires_df.iloc[0]['grid_id']}")
print(f"grid geojson: первая строка col={grid.iloc[0]['col']}, row={grid.iloc[0]['row']}")

print(fires_df[['col', 'row', 'grid_id']].head(10))

# -----------------------------
# Merge новых фич с merged_df
# -----------------------------
grid_features = ['grid_id', 'water_ratio', 'wetland_ratio', 'road_density']

# Проверяем, есть ли merged_df (если нет, создаём из fires_df + weather_df)
if 'merged_df' not in locals():
    merged_df = pd.merge(
        fires_df,
        weather_df,
        on=['grid_id', 'date'],
        how='left'
    )

# Теперь добавляем фичи с сетки
merged_df = pd.merge(
    merged_df,
    grid[grid_features],
    on='grid_id',
    how='left'
)

# Убираем дубликаты колонок, если что
merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()]

print(f"\n✅ Результат merge с новыми фичами: {len(merged_df)} строк × {len(merged_df.columns)} колонок")
print("Колонки:", merged_df.columns.tolist())

# -----------------------------
# Отсечение пустых месяцев + заполнение медианой
# -----------------------------
print("\n Отсечение зимних/осенних месяцев и заполнение NaN медианой...")

# Сохраняем только месяцы с данными (апрель-сентябрь)
merged_df = merged_df[merged_df['date'].dt.month.isin([4,5,6,7,8,9])]

print(f" Датасет после отсечения: {len(merged_df)} строк")
print(f"Диапазон дат: {merged_df['date'].min()} - {merged_df['date'].max()}")

# Смотрим, сколько NaN осталось в ключевых погодных колонках
weather_cols = ['t2m','d2m','skt','tp','u10','v10','cape','cin','kx','totalx',
                'cvh','cvl','tvh','tvl','lai_hv','lai_lv','cl','mxtpr','fg10']

print("\nПроцент NaN в погодных колонках:")
print((merged_df[weather_cols].isna().mean()*100).round(2))

# Заполняем медианой по каждой колонке
for c in weather_cols:
    median_val = merged_df[c].median()
    merged_df[c] = merged_df[c].fillna(median_val)

print("\n NaN заполнены медианой")
print("Процент NaN после заполнения:", merged_df[weather_cols].isna().sum().sum())

# -----------------------------
# ВРЕМЕННЫЕ ФИЧИ (ТОЛЬКО ИЗ ПРОШЛОГО)
# -----------------------------
import numpy as np

print("\n Расчёт временных фич...")

merged_df = merged_df.sort_values(["grid_id", "date"])

# Скорость ветра
merged_df["wind_speed"] = np.sqrt(
    merged_df["u10"]**2 + merged_df["v10"]**2
)

merged_df["wind_3d_mean"] = (
    merged_df
    .groupby("grid_id")["wind_speed"]
    .shift(1)
    .rolling(3, min_periods=1)
    .mean()
    .reset_index(level=0, drop=True)
)

# Температура
merged_df["temp_7d_mean"] = (
    merged_df
    .groupby("grid_id")["t2m"]
    .shift(1)
    .rolling(7, min_periods=1)
    .mean()
    .reset_index(level=0, drop=True)
)

# Осадки
merged_df["rain_5d_sum"] = (
    merged_df
    .groupby("grid_id")["tp"]
    .shift(1)
    .rolling(5, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)

# История пожаров
merged_df["fire_last_7d"] = (
    merged_df
    .groupby("grid_id")["fire_occurred"]
    .shift(1)
    .rolling(7, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)

merged_df["fire_last_30d"] = (
    merged_df
    .groupby("grid_id")["fire_occurred"]
    .shift(1)
    .rolling(30, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)

merged_df["fire_last_year"] = (
    merged_df
    .groupby("grid_id")["fire_occurred"]
    .shift(1)
    .rolling(365, min_periods=1)
    .sum()
    .reset_index(level=0, drop=True)
)

print(" Временные фичи добавлены")

import json

# Создаём словарь соответствия
district_mapping = dict(enumerate(merged_df["district"].astype("category").cat.categories))
district_mapping = {name: code for code, name in enumerate(merged_df["district"].astype("category").cat.categories)}

# Сохраняем в JSON
with open(r".\data\district_mapping.json", "w", encoding="utf-8") as f:
    json.dump(district_mapping, f, ensure_ascii=False, indent=2)

# Перезаписываем колонку district числами
merged_df["district"] = merged_df["district"].map(district_mapping)

print(" district заменён на числа, mapping сохранён в district_mapping.json")

# dominant_daynight → 0/1
merged_df["dominant_daynight_id"] = merged_df["dominant_daynight"].map({"D":0, "N":1})

# -----------------------------
# Сохраняем результат
# -----------------------------
output_file = r".\data\ML_fire_dataset.csv"
merged_df.to_csv(output_file, index=False)

print(f"\n💾 Итоговый датасет сохранен: {output_file}") 
print(f"📊 Размер: {len(merged_df):,} строк × {len(merged_df.columns)} колонок")
print("\n🎉 Готово!")

