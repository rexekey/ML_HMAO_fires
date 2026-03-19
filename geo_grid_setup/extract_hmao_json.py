# Этот скрипт перезаписывает границы ХМАО из большого файла со всеми границами субъектов РФ
# в отдельный файл

import json
import os

# Пути к файлам
input_file = r"../raw_data/RF_municipalitets_boundaries.json"
output_dir = r"../proceed_data"
output_file = os.path.join(output_dir, "Khanty-Mansiy_boundaries.json")  # итоговый файл

# Открываем исходный GeoJSON
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# Ищем объект ХМАО по имени
# В GeoJSON каждый регион — это элемент списка data["features"]
# Имя региона лежит в feature["properties"]["name"]
khmao = next(feature for feature in data["features"] if feature["properties"]["name"] == "Khanty-Mansiy")

# Сохраняем только ХМАО в отдельный JSON-файл
with open(output_file, "w", encoding="utf-8") as f_out:
    json.dump(khmao, f_out, ensure_ascii=False, indent=2)

print("Файл Khanty-Mansiy_boundaries.json успешно создан в папке /proceed_data.")