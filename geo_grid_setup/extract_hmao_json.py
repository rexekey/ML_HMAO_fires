import json
import os

# Пути к файлам
input_file = r"../raw_data/RF_municipalitets_boundaries.json"
output_dir = r"../proceed_data"
output_file = os.path.join(output_dir, "Khanty-Mansiy_boundaries.json")

# Открываем исходный GeoJSON
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# Ищем объект ХМАО по имени
khmao = next(feature for feature in data["features"] if feature["properties"]["name"] == "Khanty-Mansiy")

# Сохраняем только ХМАО в отдельный JSON-файл
with open(output_file, "w", encoding="utf-8") as f_out:
    json.dump(khmao, f_out, ensure_ascii=False, indent=2)