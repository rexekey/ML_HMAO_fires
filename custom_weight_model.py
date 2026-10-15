import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc, recall_score, precision_score
import matplotlib.pyplot as plt

# 1. Загрузка данных
df = pd.read_csv("./data/ML_fire_dataset.csv", parse_dates=["date"], low_memory=False)
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)
df["rh_deficit"] = df["t2m"] - df["d2m"]

# Твой список фичей (сократил для краткости, подставь свой полный список)
features = ['t2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density','wind_speed','wind_3d_mean',
    'temp_7d_mean','rain_5d_sum','fire_last_7d_smooth','fire_last_30d','fire_last_year',
    'rh_deficit', 'storm_potential', 'wind_dryness', 'is_weekend', 'rh_deficit_7d_mean'] 
target = "fire_occurred"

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

# Split
train = df[df["date"].dt.year <= 2017].copy()
test = df[df["date"].dt.year >= 2021].copy()
test_cold = test[test["t2m"] < (18 + 273.15)].copy()

X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
X_cold, y_cold = test_cold[features], test_cold[target]

# -----------------------------
# 2. РАСЧЕТ УМНЫХ ВЕСОВ (SMART WEIGHTS)
# -----------------------------
def get_operational_weights(df_train, n_penalty=5, k_cold_penalty=2.0):
    # Считаем реальный дисбаланс
    imbalance_ratio = (df_train[target] == 0).sum() / (df_train[target] == 1).sum()
    print(f"Detected Imbalance Ratio: {imbalance_ratio:.2f}")
    
    weights = np.ones(len(df_train))
    is_fire = (df_train[target] == 1)
    is_cold = (df_train["t2m"] < (18 + 273.15))
    
    # Базовая балансировка + штраф за пропуск + экстра-штраф за холод
    # Итоговый множитель для холодного пожара: ~128 * 5 * 2 = 1280
    weights[is_fire] = imbalance_ratio * n_penalty
    weights[is_fire & is_cold] *= k_cold_penalty
    
    return weights

weights = get_operational_weights(train)

# -----------------------------
# 3. ОБУЧЕНИЕ
# -----------------------------
# scale_pos_weight ставим в 1, так как веса уже в sample_weight
model_weighted = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_lambda=2.0,
    device='gpu',
    random_state=42
)

print("Обучение кастомной взвешенной модели...")
model_weighted.fit(X_train, y_train, sample_weight=weights)

# -----------------------------
# 4. ВАЛИДАЦИЯ
# -----------------------------
def print_metrics(model, X, y, name):
    probs = model.predict_proba(X)[:, 1]
    # Используем стандартный порог 0.5, так как веса уже сместили вероятности
    preds = (probs >= 0.95).astype(int)
    
    p, r, _ = precision_recall_curve(y, probs)
    print(f"\n--- {name} ---")
    print(f"PR-AUC: {auc(r, p):.4f}")
    print(f"Recall: {recall_score(y, preds):.4f}")
    print(f"Precision: {precision_score(y, preds):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y, preds)}")

print_metrics(model_weighted, X_test, y_test, "FULL TEST (Weighted)")
print_metrics(model_weighted, X_cold, y_cold, "COLD SLICE (Weighted)")