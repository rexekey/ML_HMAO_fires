import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, confusion_matrix
from sklearn.metrics import classification_report
import lightgbm as lgb
import matplotlib.pyplot as plt

# -----------------------------
# Загружаем датасет
# -----------------------------
# Колонки, которые будем использовать
cols_to_skip = ['fire_lats', 'fire_lons', 'dominant_daynight']

# Загружаем только нужные колонки + дату
df = pd.read_csv(
    r".\data\ML_fire_dataset.csv",
    parse_dates=['date'],
    usecols=lambda c: c not in cols_to_skip,
    low_memory=False
)

# Сортировка по дате
df = df.sort_values('date').reset_index(drop=True)
df['district_id'] = df['district'].astype('category').cat.codes
# -----------------------------
# Time split
# -----------------------------
train = df[(df['date'].dt.year >= 2001) & (df['date'].dt.year <= 2017)]
val   = df[(df['date'].dt.year >= 2018) & (df['date'].dt.year <= 2020)]
test  = df[(df['date'].dt.year >= 2021) & (df['date'].dt.year <= 2024)]

features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx',
    'cvh','cvl','tvh','tvl','lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density',
    'wind_speed','wind_3d_mean','temp_7d_mean','rain_5d_sum',
    'fire_last_7d','fire_last_30d','fire_last_year'
]

target = 'fire_occurred'

X_train, y_train = train[features], train[target]
X_val, y_val     = val[features], val[target]
X_test, y_test   = test[features], test[target]

# -----------------------------
# LightGBM Dataset
# -----------------------------
train_data = lgb.Dataset(X_train, label=y_train)
val_data   = lgb.Dataset(X_val, label=y_val, reference=train_data)

# -----------------------------
# Параметры
# -----------------------------
params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'max_depth': -1,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1
}

# -----------------------------
# Обучение модели
# -----------------------------
pos = sum(y_train == 1)
neg = sum(y_train == 0)
scale = neg / pos   # соотношение минорного к мажорному классу
clf = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    objective='binary',
    scale_pos_weight=scale
)

clf.fit(X_train, y_train)  # просто fit, без verbose и early_stopping

# -----------------------------
# Предсказания вероятностей
# -----------------------------
y_scores = clf.predict_proba(X_val)[:, 1]  # вероятность класса "пожар"

# -----------------------------
# Находим F1-optimal threshold
# -----------------------------
precision, recall, thresholds = precision_recall_curve(y_val, y_scores)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)  # избегаем деления на 0
best_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_idx]

print(f"F1-optimal threshold: {best_thresh:.4f}")
print(f"Precision: {precision[best_idx]:.3f}, Recall: {recall[best_idx]:.3f}, F1: {f1_scores[best_idx]:.3f}")

# -----------------------------
# Бинарные предсказания
# -----------------------------
y_pred = (y_scores >= best_thresh).astype(int)

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_val, y_pred)
print("\nConfusion Matrix:")
print(cm)

# -----------------------------
# Другие метрики
# -----------------------------
report = classification_report(y_val, y_pred, digits=3)
print("\nClassification Report:")
print(report)
importances = clf.feature_importances_
feature_names = features
importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
print(importance_df.sort_values('importance', ascending=False).head(5))