import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point


fires_archive_path = "../raw_data/fire_archive_M-C61_695308.csv"
fires_nrt_path = "../raw_data/fire_nrt_M-C61_695308.csv"
hmao_path = "../data/hmao_25km_grid_with_districts.geojson"

out_archive_path = "./fires_proceed_data/fire_archive_hmao_exact.csv"
out_nrt_path = "./fires_proceed_data/fire_nrt_hmao_exact.csv"


def clip_fires_to_hmao(fires_csv_path: str,
                       hmao_path: str,
                       out_path: str) -> None:
    """Загружаем пожары, оставляем только те, что попадают в ХМАО, сохраняем CSV."""
    # Загружаем сырые пожары и делаем GeoDataFrame в WGS84
    fires = pd.read_csv(fires_csv_path)
    fires_gdf = gpd.GeoDataFrame(
        fires,
        geometry=[Point(xy) for xy in zip(fires["longitude"], fires["latitude"])],
        crs="EPSG:4326",
    )
    print(f"[{os.path.basename(fires_csv_path)}] всего сырых точек:", len(fires_gdf))

    # Загружаем сетку ХМАО и фильтруем по district
    hmao = gpd.read_file(hmao_path)
    hmao = hmao[hmao["district"].notna() & (hmao["district"] != "")]
    print("Полигонов ХМАО (ячейки с district):", len(hmao))

    # Перепроецируем точки в CRS сетки
    fires_proj = fires_gdf.to_crs(hmao.crs)

    # Spatial join
    fires_hmao = gpd.sjoin(
        fires_proj,
        hmao[["district", "geometry"]],
        how="inner",
        predicate="within",
    )
    print(f"[{os.path.basename(fires_csv_path)}] точек внутри ХМАО:", len(fires_hmao))

    # Убираем служебное
    if "index_right" in fires_hmao.columns:
        fires_hmao = fires_hmao.drop(columns=["index_right"])

    # Возвращаем в WGS84
    fires_hmao_wgs84 = fires_hmao.to_crs("EPSG:4326")

    # Сохраняем
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fires_hmao_wgs84.to_csv(out_path, index=False)
    print(f"[{os.path.basename(fires_csv_path)}] готовый файл сохранён в:", out_path)


def main():
    clip_fires_to_hmao(fires_archive_path, hmao_path, out_archive_path)
    clip_fires_to_hmao(fires_nrt_path, hmao_path, out_nrt_path)


if __name__ == "__main__":
    main()

