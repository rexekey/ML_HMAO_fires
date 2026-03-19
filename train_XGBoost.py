import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, f1_score, recall_score, precision_score, confusion_matrix, matthews_corrcoef, auc
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

# -----------------------------
# Загружаем данные
# -----------------------------
df = pd.read_csv(
    "./data/ML_fire_dataset.csv",
    parse_dates=["date"],
    low_memory=False
)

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
# Временные фичи
# -----------------------------
df = df.sort_values(["grid_id", "date"])
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)
df["wind_3d_mean"] = df.groupby("grid_id")["wind_speed"].shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
df["temp_7d_mean"] = df.groupby("grid_id")["t2m"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
df["rain_5d_sum"] = df.groupby("grid_id")["tp"].shift(1).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_7d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(7, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_30d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(30, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_year"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(365, min_periods=1).sum().reset_index(level=0, drop=True)

# -----------------------------
# Train / Validation / Test split
# -----------------------------
train = df[df["date"].dt.year <= 2017]
val = df[(df["date"].dt.year >= 2018) & (df["date"].dt.year <= 2020)]
test = df[df["date"].dt.year >= 2021]

# -----------------------------
# Фичи и target
# -----------------------------
features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density','wind_speed','wind_3d_mean',
    'temp_7d_mean','rain_5d_sum','fire_last_7d','fire_last_30d','fire_last_year'
]

X_train = train[features]
y_train = train["fire_occurred"]
X_val = val[features]
y_val = val["fire_occurred"]
X_test = test[features]
y_test = test["fire_occurred"]

# -----------------------------
# Обучение XGBoost
# -----------------------------
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()  # дисбаланс классов
xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    n_jobs=-1,
    random_state=42,
    device='gpu'
)
xgb_model.fit(X_train, y_train)

# -----------------------------
# Прогнозы и PR-кривая
# -----------------------------
y_proba = xgb_model.predict_proba(X_val)[:,1]
precision, recall, thresholds = precision_recall_curve(y_val, y_proba)

plt.figure(figsize=(8,6))
plt.plot(recall, precision, label='XGBoost PR')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("XGBoost PR Curve")
plt.grid(True)
plt.legend()
plt.show()

# -----------------------------
# Подбор threshold компромисса (recall ~0.7 без extreme FP)
# -----------------------------
# F1-optimal threshold
f1_scores = 2*precision*recall/(precision+recall+1e-10)
best_f1_idx = np.argmax(f1_scores)
best_f1_threshold = thresholds[best_f1_idx]

print("F1-optimal Threshold:", best_f1_threshold)
print("F1-optimal Recall:", recall_score(y_val, (y_proba >= best_f1_threshold).astype(int)))
print("F1-optimal Precision:", precision_score(y_val, (y_proba >= best_f1_threshold).astype(int)))

# Теперь пробуем поднять recall чуть выше, вручную подбирая threshold
thresholds_to_try = [best_f1_threshold, 0.95, 0.92, 0.90, 0.85]

for th in thresholds_to_try:
    y_pred = (y_proba >= th).astype(int)
    print(f"\nThreshold: {th}")
    print("Recall:", recall_score(y_val, y_pred))
    print("Precision:", precision_score(y_val, y_pred))
    print("F1:", f1_score(y_val, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

# -----------------------------
# Метрики
# -----------------------------
# Выбираем threshold, который устраивает по балансу Recall/Precision
chosen_threshold = 0.95
y_pred_final = (y_proba >= chosen_threshold).astype(int)
metrics = {
    "ROC-AUC": roc_auc_score(y_val, y_proba),
    "PR-AUC": auc(recall, precision),
    "Recall": recall_score(y_val, y_pred),
    "Precision": precision_score(y_val, y_pred),
    "F1": f1_score(y_val, y_pred),
    "MCC": matthews_corrcoef(y_val, y_pred)
}

print(pd.DataFrame([metrics]))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

# Получаем вероятности
y_scores = xgb_model.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_val, y_scores)

plt.figure(figsize=(10, 6))
plt.plot(thresholds, precision[:-1], 'b--', label='Precision (Точность)', lw=2)
plt.plot(thresholds, recall[:-1], 'g-', label='Recall (Полнота)', lw=2)

# Подсвечиваем точку 0.95
plt.axvline(x=0.95, color='red', linestyle=':', label='Выбранный порог 0.95')

plt.title('Баланс между пропуском пожаров и ложными тревогами', fontsize=14)
plt.xlabel('Порог вероятности (Threshold)', fontsize=12)
plt.ylabel('Значение метрики', fontsize=12)
plt.legend(loc='lower left')
plt.grid(True, alpha=0.3)
plt.show()