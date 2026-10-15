import geopandas as gpd
import os
import zipfile

# 1. Грузим твой GeoJSON
# Учитываем, что у тебя там метры, а нам нужны градусы
gdf = gpd.read_file('proceed_data\hmao_25km_grid_in_region.geojson')

# 2. ВАЖНО: Переводим в WGS84 (градусы), иначе улетишь в Атлантику
gdf = gdf.to_crs(epsg=4326)

# 3. Сохраняем в Shapefile
# Shapefile обрежет названия колонок до 10 символов, но 'row' и 'col' выживут
output_name = 'hmao_grid_shape'
gdf.to_file(output_name, driver='ESRI Shapefile')

# 4. Архипируем все созданные файлы в .zip
# Shapefile создает .shp, .shx, .dbf, .prj и т.д. Все они нужны!
extensions = ['.shp', '.shx', '.dbf', '.prj', '.cpg']
with zipfile.ZipFile(f'{output_name}.zip', 'w') as zipf:
    for ext in extensions:
        file_path = f'{output_name}/{output_name}{ext}'
        if os.path.exists(file_path):
            zipf.write(file_path, arcname=f'{output_name}{ext}')

print(f"Готово! Загружай {output_name}.zip в Assets.")