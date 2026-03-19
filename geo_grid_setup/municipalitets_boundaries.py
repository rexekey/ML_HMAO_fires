import geopandas as gpd
import matplotlib.pyplot as plt

# 1. загружаем данные
grid = gpd.read_file("../proceed_data/hmao_25km_grid_in_region.geojson")
districts = gpd.read_file("../proceed_data/Khanty-Mansiy_municipalitets.geojson")

print(f"Загружено квадратов: {len(grid)}")
print(f"Загружено муниципалитетов: {len(districts)}")
print(f"Исходная CRS сетки: {grid.crs}")
print(f"Исходная CRS районов: {districts.crs}")

# 2. приводим ОБА слоя к EPSG:32642 (UTM zone 42N, метры)
TARGET_CRS = "EPSG:32642"

if grid.crs != TARGET_CRS:
    grid = grid.to_crs(TARGET_CRS)
    print(f"Сетка переведена в {TARGET_CRS}")

if districts.crs != TARGET_CRS:
    districts = districts.to_crs(TARGET_CRS)
    print(f"Районы переведены в {TARGET_CRS}")

# 3. создаём центроиды квадратов (для join)
grid_centroids = grid.copy()
grid_centroids["geometry"] = grid_centroids.geometry.centroid

# 4. spatial join: какому району принадлежит центр квадрата
grid_centroids_joined = gpd.sjoin(
    grid_centroids,
    districts,
    how="left",
    predicate="within"
)

# 5. удаляем служебную колонку index_right
if "index_right" in grid_centroids_joined.columns:
    grid_centroids_joined = grid_centroids_joined.drop(columns=["index_right"])

# 6. переносим информацию о районе ОБРАТНО в исходную сетку с полигонами
district_col = None
for col in grid_centroids_joined.columns:
    if col != "geometry" and ("name" in col.lower() or "название" in col.lower() or "district" in col.lower()):
        district_col = col
        break

if district_col:
    grid[district_col] = grid_centroids_joined[district_col].values
    print(f"\nИспользуем колонку для раскраски: {district_col}")

# 7. статистика
print(f"\nКолонки в сетке: {list(grid.columns)}")
if district_col:
    print(f"Квадратов с районом: {(~grid[district_col].isna()).sum()}")
    print(f"Квадратов без района: {grid[district_col].isna().sum()}")

# 8. сохраняем результат (сетка с полигонами + подписанными районами)
grid.to_file("../data/hmao_7km_grid_with_districts.geojson", driver="GeoJSON")
print("\nСохранено в ../data/hmao_7km_grid_with_districts.geojson")

# 9. ВИЗУАЛИЗАЦИЯ с легендой справа
fig, ax = plt.subplots(1, 1, figsize=(18, 10))

# рисуем сетку с заливкой по районам
if district_col:
    grid.plot(
        ax=ax,
        column=district_col,
        cmap="tab20",
        alpha=0.7,
        edgecolor="white",
        linewidth=0.5,
        legend=True,
        legend_kwds={
            "loc": "center left",
            "bbox_to_anchor": (1, 0.5),  # вынести легенду за правый край
            "fontsize": 10,
            "frameon": True,
            "title": "Муниципалитеты"
        }
    )
else:
    grid.plot(ax=ax, facecolor="lightblue", edgecolor="gray", alpha=0.6, linewidth=0.5)

# поверх рисуем границы муниципалитетов
districts.boundary.plot(ax=ax, color="black", linewidth=2)

ax.set_title("Сетка 25×25 км с муниципалитетами ХМАО (EPSG:32642)", fontsize=16, weight="bold")
ax.set_xlabel("X (метры)", fontsize=12)
ax.set_ylabel("Y (метры)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("hmao_grid_visualization.png", dpi=150, bbox_inches="tight")
print("\nВизуализация сохранена в hmao_grid_visualization.png")
plt.show()
