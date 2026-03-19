import pandas as pd
import geopandas as gpd
import json
from shapely.geometry import Point, shape
import warnings

warnings.filterwarnings('ignore')

# Загрузка сетки
with open('../data/hmao_25km_grid_with_districts.geojson', 'r', encoding='utf-8') as f:
    grid_geojson = json.load(f)

grid_data = []
for feature in grid_geojson['features']:
    grid_data.append({
        'col': feature['properties']['col'],
        'row': feature['properties']['row'],
        'district': feature['properties']['district'],
        'geometry': shape(feature['geometry'])
    })

grid_gdf = gpd.GeoDataFrame(grid_data, crs='EPSG:32642')
grid_gdf['grid_id'] = grid_gdf['row'] * 1000 + grid_gdf['col']
print(f"{len(grid_gdf)} клеток загружено")

# Загрузка пожаров
fires_archive = pd.read_csv('fires_proceed_data/fire_archive_hmao_exact.csv')
fires_nrt = pd.read_csv('fires_proceed_data/fire_nrt_hmao_exact.csv')

fires_archive['date'] = pd.to_datetime(fires_archive['acq_date'])
fires_nrt['date'] = pd.to_datetime(fires_nrt['acq_date'])

print(
    f"Archive: {len(fires_archive)} записей ({fires_archive['date'].min().date()} - {fires_archive['date'].max().date()})")
print(f"NRT: {len(fires_nrt)} записей ({fires_nrt['date'].min().date()} - {fires_nrt['date'].max().date()})")

# Spatial join

def assign_fires_to_grid(fires_df, grid_gdf):
    """Трансформирует координаты и находит клетку для каждого пожара"""
    geometry = [Point(lon, lat) for lon, lat in zip(fires_df['longitude'], fires_df['latitude'])]
    fires_gdf = gpd.GeoDataFrame(fires_df, geometry=geometry, crs='EPSG:4326')
    fires_gdf = fires_gdf.to_crs('EPSG:32642')  # Трансформация в UTM

    fires_with_grid = gpd.sjoin(
        fires_gdf,
        grid_gdf[['grid_id', 'col', 'row', 'district', 'geometry']],
        how='left',
        predicate='within'
    )

    return fires_with_grid


fires_archive_grid = assign_fires_to_grid(fires_archive, grid_gdf)
fires_nrt_grid = assign_fires_to_grid(fires_nrt, grid_gdf)
# После обрезки которую мы делали раннее, попадание должно быть 100%
print(f"Archive: {fires_archive_grid['grid_id'].notna().sum()}/{len(fires_archive_grid)} попало в клетки")
print(f"NRT: {fires_nrt_grid['grid_id'].notna().sum()}/{len(fires_nrt_grid)} попало в клетки")

# Агрегация


def aggregate_fires(fires_gdf):
    """Один день + одна клетка = одна строка с агрегированными данными"""

    agg_main = fires_gdf.groupby(['date', 'grid_id']).agg(
        fire_lats=('latitude', lambda x: ';'.join(f"{v:.4f}" for v in x)),
        fire_lons=('longitude', lambda x: ';'.join(f"{v:.4f}" for v in x)),
        max_confidence=('confidence', 'max'),
        avg_confidence=('confidence', 'mean'),
        fire_count=('confidence', 'count'),
        dominant_daynight=('daynight', lambda x: x.mode()[0] if len(x) > 0 else '')
    ).reset_index()

    # Считаем день/ночь отдельно
    daynight_counts = fires_gdf.groupby(['date', 'grid_id', 'daynight']).size().unstack(fill_value=0)
    daynight_counts['has_day_fires'] = (daynight_counts.get('D', 0) > 0).astype(int)
    daynight_counts['has_night_fires'] = (daynight_counts.get('N', 0) > 0).astype(int)
    daynight_counts = daynight_counts[['has_day_fires', 'has_night_fires']].reset_index()

    # Объединяем
    result = agg_main.merge(daynight_counts, on=['date', 'grid_id'], how='left')
    result['fire_occurred'] = 1
    result['avg_confidence'] = result['avg_confidence'].round(1)

    return result


fires_archive_agg = aggregate_fires(fires_archive_grid)
fires_nrt_agg = aggregate_fires(fires_nrt_grid)

print(f"Archive: {len(fires_archive_agg)} уникальных (дата, клетка) с пожарами")
print(f"NRT: {len(fires_nrt_agg)} уникальных (дата, клетка) с пожарами")

# Создание полных таблиц

archive_start = pd.to_datetime('2001-07-04')
archive_end = pd.to_datetime('2025-01-07')
nrt_start = pd.to_datetime('2025-01-08')
nrt_end = fires_nrt_grid['date'].max()

print(f"Archive: {archive_start.date()} - {archive_end.date()}")
print(f"NRT: {nrt_start.date()} - {nrt_end.date()}")


def create_full_table(start_date, end_date, grid_df, fires_agg, name):
    """Создает полную таблицу: каждый день × каждая клетка"""

    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    print(f"Дней: {len(dates)}, Клеток: {len(grid_df)}")
    print(f"Всего строк будет: {len(dates) * len(grid_df):,}")

    dates_df = pd.DataFrame({'date': dates, 'key': 1})
    grid_simple = grid_df[['grid_id', 'col', 'row', 'district']].copy()
    grid_simple['key'] = 1

    full_df = dates_df.merge(grid_simple, on='key').drop('key', axis=1)

    full_df = full_df.merge(fires_agg, on=['date', 'grid_id'], how='left')

    # Заполняем пропуски (дни без пожаров)
    full_df['fire_occurred'] = full_df['fire_occurred'].fillna(0).astype('int8')
    full_df['fire_count'] = full_df['fire_count'].fillna(0).astype('int8')
    full_df['max_confidence'] = full_df['max_confidence'].fillna(0).astype('int16')
    full_df['avg_confidence'] = full_df['avg_confidence'].fillna(0).astype('float32')
    full_df['has_day_fires'] = full_df['has_day_fires'].fillna(0).astype('int8')
    full_df['has_night_fires'] = full_df['has_night_fires'].fillna(0).astype('int8')
    full_df['fire_lats'] = full_df['fire_lats'].fillna('')
    full_df['fire_lons'] = full_df['fire_lons'].fillna('')
    full_df['dominant_daynight'] = full_df['dominant_daynight'].fillna('')

    # Оптимизация типов данных для экономии памяти
    full_df['grid_id'] = full_df['grid_id'].astype('int32')
    full_df['col'] = full_df['col'].astype('int16')
    full_df['row'] = full_df['row'].astype('int16')

    full_df = full_df.sort_values(['date', 'grid_id']).reset_index(drop=True)

    fires_count = full_df['fire_occurred'].sum()
    no_fires_count = (full_df['fire_occurred'] == 0).sum()
    print(f"Создано: {len(full_df):,} строк")
    print(f"С пожарами: {fires_count:,} ({fires_count / len(full_df) * 100:.2f}%)")
    print(f"Без пожаров: {no_fires_count:,} ({no_fires_count / len(full_df) * 100:.2f}%)")

    return full_df


# Фильтруем по периодам
fires_archive_period = fires_archive_agg[
    (fires_archive_agg['date'] >= archive_start) &
    (fires_archive_agg['date'] <= archive_end)
    ]

fires_nrt_period = fires_nrt_agg[
    (fires_nrt_agg['date'] >= nrt_start) &
    (fires_nrt_agg['date'] <= nrt_end)
    ]

# Создаем таблицы
archive_table = create_full_table(archive_start, archive_end, grid_gdf, fires_archive_period, "ARCHIVE")
nrt_table = create_full_table(nrt_start, nrt_end, grid_gdf, fires_nrt_period, "NRT")

# Сохранение

archive_table.to_csv('fire_dataset_archive_2001_2025.csv', index=False)
nrt_table.to_csv('fire_dataset_nrt_2025.csv', index=False)

print(f"fire_dataset_archive_2001_2025.csv ({len(archive_table):,} строк)")
print(f"fire_dataset_nrt_2025.csv ({len(nrt_table):,} строк)")

# Итоговая статистика
print("ДАТАСЕТ ГОТОВ!")

print(f"ARCHIVE (2001-07-04 до 2025-01-07):")
print(f"Строк: {len(archive_table):,}")
print(f"Пожаров: {archive_table['fire_occurred'].sum():,}")
print(f"Дисбаланс: {archive_table['fire_occurred'].mean() * 100:.3f}% пожаров")

print(f"NRT (2025-01-08 до {nrt_end.date()}):")
print(f"Строк: {len(nrt_table):,}")
print(f"Пожаров: {nrt_table['fire_occurred'].sum():,}")
print(f"Дисбаланс: {nrt_table['fire_occurred'].mean() * 100:.3f}% пожаров")

print(f"Пример строки с пожаром:")
print(archive_table[archive_table['fire_occurred'] == 1].head(1))
