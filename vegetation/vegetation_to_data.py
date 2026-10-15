import pandas as pd

# 1. Базовые типы (10, 20, 30)
print("📂 Загружаю HMAO_Type_Vegetation.csv...")
df1 = pd.read_csv('./raw_data/HMAO_Type_Vegetation.csv')
df1['grid_id'] = df1['row'] * 1000 + df1['col']

# Ищем колонки, которые являются цифрами (10, 20, 30) или начинаются на class_
cols_to_keep_1 = [c for c in df1.columns if c.isdigit() or c.startswith('class_')]
veg1 = df1[['grid_id'] + cols_to_keep_1]

# 2. Детальные типы (114, 112, 100, 40)
print("📂 Загружаю HMAO_Detailed_Vegetation.csv...")
df2 = pd.read_csv('./raw_data/HMAO_Detailed_Vegetation.csv')
df2['grid_id'] = df2['row'] * 1000 + df2['col']

# Аналогично ищем нужные колонки здесь
cols_to_keep_2 = [c for c in df2.columns if c.isdigit() or c.startswith('class_')]
veg2 = df2[['grid_id'] + cols_to_keep_2]

# 3. Соединяем таблицы растительности
print("🔗 Сливаю данные по растительности...")
# Объединяем по grid_id. Если колонки называются одинаково, pandas добавит суффиксы, 
# но у нас они должны быть разными (например, 10 и class_114)
veg_combined = pd.merge(veg1, veg2, on='grid_id', how='outer').fillna(0)

# 4. Считаем доли (share_) для ВСЕХ найденных колонок
# Исключаем только grid_id из расчетов
all_veg_cols = [c for c in veg_combined.columns if c != 'grid_id']
print(f"📊 Считаю доли для {len(all_veg_cols)} признаков: {all_veg_cols}")

veg_combined['total_px'] = veg_combined[all_veg_cols].sum(axis=1)

# Создаем доли
for col in all_veg_cols:
    # Чистим название колонки для красоты (убираем 'class_', если он есть)
    clean_name = col.replace('class_', '')
    veg_combined[f'share_{clean_name}'] = veg_combined[col] / veg_combined['total_px']

# Оставляем только grid_id и новые колонки share_
share_cols = [c for c in veg_combined.columns if c.startswith('share_')]
final_veg = veg_combined[['grid_id'] + share_cols].fillna(0)

# 5. Мерджим с основным датасетом
print("🚜 Финальный мердж с 8.2 млн строк...")
main_df = pd.read_csv('./data/ML_fire_dataset.csv')
result_df = pd.merge(main_df, final_veg, on='grid_id', how='left').fillna(0)

print(f"✅ Готово! Теперь в датасете колонки: {[c for c in result_df.columns if 'share' in c]}")
result_df.to_csv('HMAO_Final_ML_Ready.csv', index=False)