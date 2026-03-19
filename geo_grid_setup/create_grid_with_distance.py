import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.ops import nearest_points

# ==============================
# 1. Пути к файлам
# ==============================
GRID_PATH = r".\data\hmao_25km_grid_wgs84.geojson"
ROADS_PATH = r".\raw_data\gis_osm_roads_free_1.shp"
WATER_A_PATH = r".\raw_data\gis_osm_water_a_free_1.shp"
WATERWAYS_PATH = r".\raw_data\gis_osm_waterways_free_1.shp"
OUTPUT_PATH = r".\data\grid_with_distances.geojson"

# ==============================
# 2. Загрузка данных
# ==============================
grid = gpd.read_file(GRID_PATH)

roads = gpd.read_file(ROADS_PATH)

water_a = gpd.read_file(WATER_A_PATH)
waterways = gpd.read_file(WATERWAYS_PATH)

water = pd.concat([water_a, waterways], ignore_index=True)
water = gpd.GeoDataFrame(water, geometry="geometry", crs=water_a.crs)


# ==============================
# 3. Проверяем и перепроецируем CRS
# ==============================
print("Grid CRS:", grid.crs)
print("Roads CRS:", roads.crs)

if grid.crs.to_string() == "EPSG:4326":
    utm_crs = grid.estimate_utm_crs()
    print("Estimated UTM CRS:", utm_crs)
else:
    utm_crs = grid.crs

grid = grid.to_crs(utm_crs)
roads = roads.to_crs(utm_crs)
water = water.to_crs(utm_crs)

# ==============================
# 4. ОПТИМИЗАЦИЯ: Dissolve дорог и воды
# ==============================
roads_union = roads.geometry.unary_union

water_union = water.geometry.unary_union

# ==============================
# 5. Расчет расстояний через vectorized distance
# ==============================
grid['dist_to_road_m'] = grid.geometry.distance(roads_union)

grid['dist_to_water_m'] = grid.geometry.distance(water_union)

# ==============================
# 6. Сохранение результата
# ==============================
print("Saving result...")
grid.to_file(OUTPUT_PATH, driver="GeoJSON")

