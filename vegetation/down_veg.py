import ee

ee.Initialize(project='wildfire-495408')

# 1. Загружаем ту самую коллекцию, которую ты нашел
# Берем 2019 год — он считается "золотым стандартом" для этой коллекции
landcover = ee.ImageCollection("COPERNICUS/Landcover/100m/Proba-V-C3/Global") \
              .filterDate('2019-01-01', '2019-12-31') \
              .first() \
              .select('discrete_classification')

# 2. Твоя сетка из Assets
grid = ee.FeatureCollection('projects/wildfire-495408/assets/hmao_grid_shape')

# 3. Список классов, которые нам критически важны для ХМАО и статьи
# 114: Хвойные, 112: Лиственные, 100: Мхи/Лишайники, 90: Болота
target_classes = [114, 112, 124, 100, 90, 40] 

def calculate_detailed_veg(feature):
    stats = landcover.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=feature.geometry(),
        scale=100, 
        maxPixels=1e10
    )
    
    counts = ee.Dictionary(stats.get('discrete_classification'))
    
    # Создаем базовый словарь с твоими ключами
    results = ee.Dictionary({
        'row': feature.get('row'),
        'col': feature.get('col'),
        'area_km2': feature.get('area_km2')
    })
    
    # Проходим по нужным классам и проверяем их наличие
    for cls in target_classes:
        cls_str = str(cls)
        # Если класс есть в словаре - берем число, если нет - берем 0
        count = ee.Number(ee.Algorithms.If(counts.contains(cls_str), counts.get(cls_str), 0))
        results = results.set(f'class_{cls_str}', count)
        
    return feature.set(results)

# 4. Погнали!
processed_grid = grid.map(calculate_detailed_veg)

# 5. Экспорт
task = ee.batch.Export.table.toDrive(
    collection=processed_grid,
    description='HMAO_Detailed_Vegetation_Q2',
    fileFormat='CSV',
    selectors=['row', 'col', 'area_km2', 'class_114', 'class_112', 'class_100', 'class_90', 'class_40']
)
task.start()

print("🚀 Магия запущена! Чекай вкладку Tasks в GEE.")

#смотри, мне нужно:

#из файла HMAO_Type_Vegetation.csv достать классы 10,20,30 (это колонки)

#из файла HMAO_Detailed_Vegetation.csv достать классы 