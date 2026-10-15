import ee

# 1. Авторизация (если запускаешь на новом месте, можно оставить, 
# но обычно достаточно один раз сделать в терминале)
# ee.Authenticate() 

# 2. Инициализация с указанием твоего проекта
# Название проекта возьми в консоли Google Cloud или в GEE Code Editor (справа сверху)
ee.Initialize(project='wildfire-495408')

# Теперь твой код сработает
dataset = ee.ImageCollection('ESA/WorldCover/v200').first()
print(dataset.getInfo())
import geemap.core as geemap

dataset = ee.ImageCollection('ESA/WorldCover/v200').first()

visualization = {'bands': ['Map']}

m = geemap.Map()
m.center_object(dataset)
m.add_layer(dataset, visualization, 'Landcover')
m