import math
import geopandas as gpd
from shapely import geometry as geom
import matplotlib.pyplot as plt


"""Отвизуализируем наши исходные данные границ округа"""


gdf = gpd.read_file(r".\raw_data\RF_municipalitets_boundaries.json")
hmao = gdf[gdf['name'] == "Khanty-Mansiy"]

fig, ax = plt.subplots(figsize=(8,8))
hmao.plot(ax=ax, color='lightgreen', edgecolor='black')
ax.set_title("Границы ХМАО (Khanty-Mansiy)")
plt.show()


# Параметры
input_file = r'./proceed_data/Khanty-Mansiy_boundaries.json'
cell_size_m = 25000 # 7км в метрах
output_all = r'./proceed_data/hmao_7km_grid_all.geojson'
output_region = r'./proceed_data/hmao_7km_grid_in_region.geojson'
crs_metric_epsg = 32642 # UTM zone

# Загрузка границы
hmao = gpd.read_file(input_file)
if hmao.empty:
    raise SystemExit("Файл с границей пуст или не найден")

# Объединяем в один полигон
region = hmao.union_all()

# Переводим в метры
hmao_m = hmao.to_crs(epsg=crs_metric_epsg)
region_m = hmao_m.union_all()

# Вычисляем границы bounding-box
minx, miny, maxx, maxy = region_m.bounds

# Считаем число столбцов и строк для покрытия bounding-box
nx = math.ceil((maxx - minx) / cell_size_m)
ny = math.ceil((maxy - miny) / cell_size_m)

# Формируем всю сетку (grid_all) и одновременно собираем сетку внутри региона (grid_region)
all_geoms = []
all_cols = []
all_rows = []
all_area_km2 = [] # реальная площадь ячейка (для полной ячейки это cell_size_m^2 / 1e6)

in_geoms = []
in_cols = []
in_rows = []
in_area_km2 = [] # площадь пересечения cell n region (км^2)

full_cell_area_km2 = (cell_size_m ** 2) / 1e6 # площадь полного квадрата в км^2

for i in range(nx):
    for j in range(ny):
        x0 = minx + i * cell_size_m
        y0 = miny + j * cell_size_m
        cell = geom.box(x0, y0, x0 + cell_size_m, y0 + cell_size_m)
        # сохраняем для всей сетки
        all_geoms.append(cell)
        all_cols.append(i)
        all_rows.append(j)
        # для полной сетки площадью считаем полную площадь (в CRS метрах)
        # но для точности можно взять cell.area (оно тоже в м^2)
        all_area_km2.append(cell.area / 1e6)

        # если пересекается с регионом, добавляем в отдельную коллекцию и считаем реальную площадь (пересечения)
        if cell.intersects(region_m):
            inter = cell.intersection(region_m)
            in_geoms.append(inter) # можно сохранить весь пересечённый полигон
            in_cols.append(i)
            in_rows.append(j)
            in_area_km2.append(inter.area / 1e6)

# Создаём GeoDataFrame's с правильным CRS
grid_all = gpd.GeoDataFrame({
    'geometry': all_geoms,
    'col': all_cols,
    'row': all_rows,
    'area_km2': all_area_km2
}, crs=hmao_m.crs)

# Для grid_region используем уже пересечённые геометрии (intersections),
# чтобы площадь отражала реальную площадь внутри границы
grid_region = gpd.GeoDataFrame({
    'geometry': in_geoms,
    'col': in_cols,
    'row': in_rows,
    'area_km2': in_area_km2
}, crs=hmao_m.crs)

# Выводим статистику
print(f"Сетка bounding-box: {nx} столбцов * {ny} строк = {nx * ny} ячеек всего")
print(f"Ячеек, пересекающихся с ХМАО: {len(grid_region)}")
print(f"Полная площадь одной ячейки (если не обрезана): {full_cell_area_km2:.2f} км^2")
print(f"Общая площадь, покрытая пересекающимися ячейками: {sum(grid_region['area_km2']):.2f} км^2")

# Сохраняем оба слоя в файлы GeoJSON
grid_all.to_file(output_all, driver='GeoJSON')
grid_region.to_file(output_region, driver='GeoJSON')
print(f"Сохранено: вся сетка -> {output_all}")
print(f"Сохранено: сетка внутри ХМАО -> {output_region}")

# Визуализация: две панели. Вся сетка и сетка внутри региона
fig, axes = plt.subplots(1, 2, figsize=(18, 9))

# Левый: вся сетка (границы) + граница региона
grid_all.boundary.plot(ax=axes[0], linewidth=0.4, color='gray')
hmao_m.boundary.plot(ax=axes[0], color='red', linewidth=1)
axes[0].set_title("Вся сетка bounding-box (25*25км)")
axes[0].axis('off')

# Правый: залитые ячейки внутри региона + граница региона
grid_region.plot(ax=axes[1], edgecolor='black', linewidth=0.2, alpha=0.7)
hmao_m.boundary.plot(ax=axes[1], color='red', linewidth=1)
axes[1].set_title("Ячейки, пересекающиеся с ХМАО (реальные площади)")
axes[1].axis('off')

plt.tight_layout()
plt.show()