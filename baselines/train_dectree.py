import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, 
    precision_recall_curve, 
    f1_score, 
    recall_score, 
    classification_report
)
import joblib
import shap
import matplotlib.pyplot as plt

# 1. Загрузка данных
df = pd.read_csv(
    './data/HMAO_wildfire_dataset.csv',
    parse_dates=["date"],
    low_memory=False) 


# 3. Подготовка признаков
# Выдели список колонок-фичей, которые ты подготовил
# -----------------------------
# Убираем колонки координат
# -----------------------------
df = df.drop(columns=['fire_lats', 'fire_lons'])

# -----------------------------
# Обработка бинарной фичи dominant_daynight
# -----------------------------
# D = день → 0, N = ночь → 1, NaN → 0
df["dominant_daynight"] = df["dominant_daynight"].map({'D': 0, 'N': 1}).fillna(0).astype(int)

# -----------------------------
# Временные и физические фичи (Feature Engineering)
# -----------------------------
df = df.sort_values(["grid_id", "date"])

# 1. Базовая метеорология
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)

# 2. Дефицит точки росы (RH Deficit) - Ключ к "сухости" при низких температурах
# Чем больше разница между t2m и d2m, тем суше воздух.
df["rh_deficit"] = df["t2m"] - df["d2m"]

# 3. Индекс грозовой опасности (Instability Index)
# Энергия есть (CAPE), а блокировки (CIN) мало. +1 для защиты от деления на ноль.
df["storm_potential"] = df["cape"] / (np.abs(df["cin"]) + 1.0)

# 4. Взаимодействие ветра и сухости (Fire Spread Potential)
# Пожар на 16 градусах при сильном ветре и сухом воздухе опаснее, чем при 30 градусах и штиле.
df["wind_dryness"] = df["wind_speed"] * df["rh_deficit"]

# 5. Антропогенный триггер (Weekend/Holiday)
# Люди в ХМАО создают "искры" по расписанию. 5 = суббота, 6 = воскресенье.
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

# 6. Скользящие средние (оставляем твою базу + добавляем rh_deficit_7d)
df["wind_3d_mean"] = df.groupby("grid_id")["wind_speed"].shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
df["temp_7d_mean"] = df.groupby("grid_id")["t2m"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
df["rh_deficit_7d_mean"] = df.groupby("grid_id")["rh_deficit"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
df["rain_5d_sum"] = df.groupby("grid_id")["tp"].shift(1).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)

# 7. История пожаров
df["fire_last_7d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(7, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_30d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(30, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_year"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(365, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_7d_smooth"] = df.groupby("grid_id")["fire_last_7d"].transform(lambda x: x.rolling(7, min_periods=1).mean())

# -----------------------------
# Обновляем список фичей (ВАЖНО!)
# -----------------------------
features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density','wind_speed','wind_3d_mean',
    'temp_7d_mean','rain_5d_sum','fire_last_7d_smooth','fire_last_30d','fire_last_year',
    'rh_deficit', 'storm_potential', 'wind_dryness', 'is_weekend', 'rh_deficit_7d_mean','share_10',
    'share_20','share_30','share_90','share_114','share_112','share_100','share_40'
]
target = 'fire_occurred'
# Убираем строки, где не смогли посчитать скользящие средние (начало истории)
# Для Q2: мы дропаем только те строки, где нет полной истории для признаков
initial_count = len(df)
df = df.dropna(subset=features + [target])
final_count = len(df)

print(f"Dropped {initial_count - final_count} rows containing NaNs from rolling windows.")
# 2. Сплит по твоей логике
print("Splitting data...")
train_df = df[df["date"].dt.year <= 2017].copy()
test_df = df[df["date"].dt.year >= 2021].copy()

# Подвыборка для "холодных" пожаров
test_cold_df = test_df[test_df["t2m"] < (18 + 273.15)].copy()


X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

X_test_cold = test_cold_df[features]
y_test_cold = test_cold_df[target]

from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Обучение
print("Training Decision Tree...")
# Ограничиваем глубину, чтобы не переобучиться в космос
tree_model = DecisionTreeClassifier(
    class_weight='balanced',
    max_depth=10,        # Для 8.2 млн строк 10-15 - это разумный предел для бейзлайна
    min_samples_leaf=100, # Чтобы не выделять каждый куст в отдельный лист
    random_state=42
)

tree_model.fit(X_train, y_train) # Используем исходные X, не scaled

def evaluate_model(X, y, name="Test"):
    probs = tree_model.predict_proba(X)[:, 1]
    preds = tree_model.predict(X)
    
    pr_auc = average_precision_score(y, probs)
    recall = recall_score(y, preds)
    f1 = f1_score(y, preds)
    
    print(f"\n--- Metrics for {name} ---")
    print(f"PR-AUC (Average Precision): {pr_auc:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    # classification_report покажет precision/recall для каждого класса
    print(classification_report(y, preds))

# 2. Метрики (используй ту же функцию evaluate_model, что для логрега)
evaluate_model(X_test, y_test, name="Decision Tree - Full Test")
evaluate_model(X_test_cold, y_test_cold, name="Decision Tree - Cold Test")

# 3. Визуализация структуры (первые уровни)
import matplotlib.pyplot as plt
plt.figure(figsize=(20,10))
plot_tree(tree_model, max_depth=2, feature_names=features, filled=True, class_names=['No Fire', 'Fire'])
plt.title("Decision Tree Structure (Top 3 levels)")
plt.savefig('tree_structure.png', dpi=300)
plt.show()


print("Preparing SHAP data...")
# Собираем тестовые данные обратно для удобства сэмплинга
X_test_df = pd.DataFrame(X_test, columns=features)
X_sample = X_test_df.sample(500, random_state=42) 

explainer = shap.TreeExplainer(tree_model)

# 2. Считаем SHAP values
# Важно: TreeExplainer возвращает список для каждого класса [0, 1]
# Нам нужен индекс [1] — это вклад в предсказание ПОЖАРА
shap_values = explainer.shap_values(X_sample)

# Если shap_values вернул список (для классификации), берем второй элемент
if isinstance(shap_values, list):
    shap_values_to_plot = shap_values[1]
else:
    # В новых версиях может вернуть массив сразу для положительного класса
    shap_values_to_plot = shap_values

# 3. Визуализация (те же графики, что и раньше)
shap.summary_plot(shap_values_to_plot, X_sample, feature_names=features)