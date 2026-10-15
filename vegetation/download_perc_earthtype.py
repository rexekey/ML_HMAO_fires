import ee

# 1. Авторизация и инициализация
# Убедись, что project_id совпадает с твоим проектом в Google Cloud
ee.Initialize(project='wildfire-495408')

# 2. Загружаем данные
# ESA WorldCover 2021 (разрешение 10 метров)
worldcover = ee.Image('ESA/WorldCover/v200/2021')

# Твоя сетка, которую ты загрузил в Assets
# Путь можно скопировать в GEE во вкладке Assets, нажав на файл
grid_path = 'projects/wildfire-495408/assets/hmao_grid_shape'
grid = ee.FeatureCollection(grid_path)

# 3. Агрегация данных (Magic Step)
# Мы используем frequencyHistogram, чтобы посчитать количество пикселей каждого типа
def calculate_veg(feature):
    stats = worldcover.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=feature.geometry(),
        scale=10, # считаем в родном разрешении 10м для максимальной точности
        maxPixels=1e10
    )
    # Получаем словарь с частотами и превращаем его в свойства объекта
    counts = ee.Dictionary(stats.get('Map'))
    return feature.set(counts)

# Прогоняем функцию по всем 966 ячейкам
processed_grid = grid.map(calculate_veg)

# 4. Настройка экспорта
# Мы выбираем, какие колонки нам нужны в итоговом CSV
# 'row' и 'col' — твои ключи, остальное — коды классов (10, 100 и т.д.)
# 10 — леса; 20 — кустарники; 30 — травянистая растительность; 90 — болота
# GEE автоматически добавит колонки для каждого найденного класса
task = ee.batch.Export.table.toDrive(
    collection=processed_grid,
    description='HMAO_Vegetation_Final_Stats',
    fileFormat='CSV',
    # Если хочешь только конкретные колонки, можно добавить selectors
    # Но лучше оставить всё, чтобы потом отфильтровать в Pandas
)

# 5. Запуск задачи
task.start()

print("✅ Задача успешно отправлена в Google Earth Engine!")
print("1. Зайди в браузер: https://code.earthengine.google.com/")
print("2. Справа нажми вкладку 'Tasks'.")
print("3. Напротив 'HMAO_Vegetation_Final_Stats' нажми кнопку 'RUN'.")
print("4. После завершения (синяя галочка) ищи файл на своем Google Drive.")