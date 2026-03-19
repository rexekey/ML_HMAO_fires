import pandas as pd
import geopandas as gpd
import json
from shapely.geometry import Point, shape

# Загружаем
with open('../data/hmao_25km_grid_with_districts.geojson', 'r') as f:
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

fires = pd.read_csv('fires_proceed_data/fire_archive_hmao_exact.csv')
fires['date'] = pd.to_datetime(fires['acq_date'])

geometry = [Point(lon, lat) for lon, lat in zip(fires['longitude'], fires['latitude'])]
fires_gdf = gpd.GeoDataFrame(fires, geometry=geometry, crs='EPSG:4326')
fires_gdf = fires_gdf.to_crs('EPSG:32642')

# Тест 1: within
fires_within = gpd.sjoin(fires_gdf, grid_gdf[['grid_id', 'geometry']], how='left', predicate='within')
matched_within = fires_within['grid_id'].notna().sum()

# Тест 2: intersects
fires_intersects = gpd.sjoin(fires_gdf, grid_gdf[['grid_id', 'geometry']], how='left', predicate='intersects')
matched_intersects = fires_intersects['grid_id'].notna().sum()

print(f"СРАВНЕНИЕ:")
print(f"Всего пожаров: {len(fires_gdf)}")
print(f"Within: {matched_within} ({matched_within/len(fires_gdf)*100:.2f}%)")
print(f"Intersects: {matched_intersects} ({matched_intersects/len(fires_gdf)*100:.2f}%)")
print(f"Разница: {matched_intersects - matched_within} пожаров")
