import pandas as pd
import cdsapi
from tqdm import tqdm
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# -----------------------------
# Анализ данных о пожарах
# -----------------------------
fires_df = pd.read_csv(r".\data\fire_dataset_archive_2001_2025.csv", low_memory=False)
fires_df['date'] = pd.to_datetime(fires_df['date'])

# Получаем уникальные год-месяц комбинации
fires_df['year_month'] = fires_df['date'].dt.to_period('M')
unique_periods = sorted(fires_df['year_month'].unique())

# Фильтруем только апрель-сентябрь
unique_periods = [p for p in unique_periods if 4 <= p.month <= 9]

print(f"Найдено пожаров: {len(fires_df)}")
print(f"Уникальных месяцев (апрель-сентябрь): {len(unique_periods)}")
print(f"Период: {unique_periods[0]} - {unique_periods[-1]}")
print(f"Примерный размер: ~{len(unique_periods) * 80}MB = ~{len(unique_periods) * 80 / 1024:.1f}GB")

# -----------------------------
# Переменные для скачивания
# -----------------------------
variables = [
    '2m_temperature',
    '2m_dewpoint_temperature',
    'skin_temperature',
    'total_precipitation',
    'convective_precipitation',
    'maximum_total_precipitation_rate_since_previous_post_processing',
    'large_scale_precipitation',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    '10m_wind_gust_since_previous_post_processing',
    'convective_available_potential_energy',
    'convective_inhibition',
    'k_index',
    'total_totals_index',
    'high_vegetation_cover',
    'low_vegetation_cover',
    'type_of_high_vegetation',
    'type_of_low_vegetation',
    'leaf_area_index_high_vegetation',
    'leaf_area_index_low_vegetation',
    'lake_cover'
]

output_dir = r".\data\weather_hmao_nc"
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# Функция скачивания
# -----------------------------
def download_month(period, variables, output_dir):
    """Функция для скачивания одного месяца"""
    year = period.year
    month = period.month
    
    output_file = os.path.join(output_dir, f'era5_hmao_{year}_{str(month).zfill(2)}.nc')
    
    # Пропускаем существующие файлы
    if os.path.exists(output_file):
        return (year, month, 'skipped', 0)
    
    # Определяем количество дней
    if month in [4,6,9]:
        days = 30
    else:  # май, июль, август
        days = 31
    
    start_time = datetime.now()
    
    try:
        c = cdsapi.Client()
        c.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': variables,
                'year': str(year),
                'month': str(month).zfill(2),
                'day': [str(d).zfill(2) for d in range(1, days+1)],
                'time': ['00:00', '06:00', '12:00', '18:00'],
                'format': 'netcdf',
                'area': [66, 64, 59, 85]  # ХМАО
            },
            output_file
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        file_size = os.path.getsize(output_file) / (1024*1024)  # MB
        
        return (year, month, 'success', elapsed, file_size)
    
    except Exception as e:
        return (year, month, f'error: {str(e)}', 0, 0)

# -----------------------------
# Параллельное скачивание
# -----------------------------
print(f"\n Начинаем скачивание в 4 потока...")
print(f"Старт: {datetime.now().strftime('%H:%M:%S')}\n")

results = {
    'success': [],
    'skipped': [],
    'errors': []
}

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = {executor.submit(download_month, period, variables, output_dir): period 
               for period in unique_periods}
    
    with tqdm(total=len(futures), desc="Progress", unit="month") as pbar:
        for future in as_completed(futures):
            result = future.result()
            year, month, status = result[0], result[1], result[2]
            
            if status == 'success':
                elapsed, size = result[3], result[4]
                results['success'].append((year, month, elapsed, size))
                print(f"{year}-{month:02d} | {elapsed:.1f}s | {size:.1f}MB")
            elif status == 'skipped':
                results['skipped'].append((year, month))
            else:
                results['errors'].append((year, month, status))
                print(f"{year}-{month:02d}: {status}")
            
            pbar.update(1)

# -----------------------------
# Итоги
# -----------------------------
print("\n" + "="*60)
print(f"Скачивание завершено!")
print(f"Финиш: {datetime.now().strftime('%H:%M:%S')}")
print(f"Успешно: {len(results['success'])}")
print(f"Пропущено: {len(results['skipped'])}")
print(f"Ошибок: {len(results['errors'])}")

if results['success']:
    avg_time = sum(r[2] for r in results['success']) / len(results['success'])
    total_size = sum(r[3] for r in results['success'])
    print(f"Среднее время на месяц: {avg_time:.1f}s")
    print(f"Общий размер: {total_size:.1f}MB = {total_size/1024:.2f}GB")

if results['errors']:
    print("\nНе удалось скачать:")
    for year, month, error in results['errors']:
        print(f"  - {year}-{month:02d}: {error}")