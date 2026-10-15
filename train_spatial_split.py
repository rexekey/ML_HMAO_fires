import pandas as pd
import numpy as np
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, f1_score,
    recall_score, precision_score, confusion_matrix,
    matthews_corrcoef, auc
)
import xgboost as xgb
import matplotlib.pyplot as plt

# -----------------------------
# Параметры
# -----------------------------
TEST_DISTRICT = 1

# -----------------------------
# Загружаем данные
# -----------------------------
df = pd.read_csv(
    "./data/HMAO_wildfire_dataset.csv",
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
df["dominant_daynight"] = df["dominant_daynight"].map({'D': 0, 'N': 1}).fillna(0).astype(int)

# -----------------------------
# Временные и физические фичи (Feature Engineering)
# -----------------------------
df = df.sort_values(["grid_id", "date"])

# 1. Базовая метеорология
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)

# 2. Дефицит точки росы (RH Deficit)
df["rh_deficit"] = df["t2m"] - df["d2m"]

# 3. Индекс грозовой опасности
df["storm_potential"] = df["cape"] / (np.abs(df["cin"]) + 1.0)

# 4. Взаимодействие ветра и сухости
df["wind_dryness"] = df["wind_speed"] * df["rh_deficit"]

# 5. Антропогенный триггер
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

# 6. Скользящие средние
df["wind_3d_mean"] = df.groupby("grid_id")["wind_speed"].shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
df["temp_7d_mean"] = df.groupby("grid_id")["t2m"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
df["rh_deficit_7d_mean"] = df.groupby("grid_id")["rh_deficit"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
df["rain_5d_sum"] = df.groupby("grid_id")["tp"].shift(1).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)

# 7. История пожаров (Исправлен потенциальный data leakage в smooth)
df["fire_last_7d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(7, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_30d"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(30, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_year"] = df.groupby("grid_id")["fire_occurred"].shift(1).rolling(365, min_periods=1).sum().reset_index(level=0, drop=True)
df["fire_last_7d_smooth"] = df.groupby("grid_id")["fire_last_7d"].shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)

# -----------------------------
# Обновляем список фичей
# -----------------------------
features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density','wind_speed','wind_3d_mean',
    'temp_7d_mean','rain_5d_sum','fire_last_7d_smooth','fire_last_30d','fire_last_year',
    'rh_deficit', 'storm_potential', 'wind_dryness', 'is_weekend', 'rh_deficit_7d_mean',
    'share_10','share_20','share_30','share_90','share_114','share_112','share_100','share_40'
]

# -----------------------------
# Spatial split (Первичный тест для District 1)
# -----------------------------
train = df[df["district"] != TEST_DISTRICT].copy()
test  = df[df["district"] == TEST_DISTRICT].copy()

X_train = train[features]
y_train = train["fire_occurred"]
X_test = test[features]
y_test = test["fire_occurred"]

# Обучение базовой модели со scale_pos_weight
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()

xgb_base = xgb.XGBClassifier(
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
xgb_base.fit(X_train, y_train)

y_proba = xgb_base.predict_proba(X_test)[:,1]
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

f1_scores = 2*precision*recall/(precision+recall+1e-10)
best_threshold = thresholds[np.argmax(f1_scores)]

# -----------------------------
# Функция Focal Loss (Вынесена из цикла, поправлены отступы)
# -----------------------------
def pure_focal_loss(y_true, y_pred):
    p = 1.0 / (1.0 + np.exp(-y_pred))
    p_t = y_true * p + (1.0 - y_true) * (1.0 - p)
    
    gamma = 2.0
    alpha = 0.25
    focal_weight = alpha * ((1.0 - p_t) ** gamma)
    
    grad = focal_weight * (p - y_true)
    
    pt_clipped = np.clip(p_t, 1e-7, 1.0)
    hess_modifier = 1.0 + gamma * p_t * (-np.log(pt_clipped))
    hess = focal_weight * hess_modifier * p * (1.0 - p)
    
    return grad, hess

# -----------------------------
# Цикл кросс-валидации по всем дистриктам
# -----------------------------
threshold_temp = 286.87  # Порог 18°C
all_districts = [d for d in sorted(df['district'].unique()) if pd.notna(d)]
results_list = []

for dist in all_districts:
    print(f"\n=========================================")
    print(f"Processing District {dist}...")
    
    # Сплит
    train_subset = df[df["district"] != dist].copy()
    test_subset  = df[df["district"] == dist].copy()
    
    if test_subset["fire_occurred"].sum() == 0:
        print(f"Skipping District {dist}: No fires in test set.")
        continue

    X_tr = train_subset[features]
    y_tr = train_subset["fire_occurred"]
    X_te = test_subset[features]
    y_te = test_subset["fire_occurred"]
    
    # Обучение модели с Focal Loss на локальном фолде
    xgb_focal = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        colsample_bynode=0.7,
        objective=pure_focal_loss,   
        reg_lambda=2.0,
        eval_metric='aucpr',         
        n_jobs=-1,
        random_state=42,
        device='gpu'
    )

    print(f"Запуск обучения модели на чистом Focal Loss для фолда {dist}...")
    # ИСПРАВЛЕНО: Теперь учимся на данных фолда (X_tr, y_tr)
    xgb_focal.fit(X_tr, y_tr)
    
    # Прогноз (ИСПРАВЛЕНО: имя модели изменено на xgb_focal)
    probs = xgb_focal.predict_proba(X_te)[:, 1]
    prec, rec, thres = precision_recall_curve(y_te, probs)
    
    # Поиск локального оптимального порога по F1
    f1s = 2 * prec * rec / (prec + rec + 1e-10)
    best_th = thres[np.argmax(f1s)]
    preds = (probs >= best_th).astype(int)
    
    # Срезы по температуре
    m_cold = X_te['t2m'] < threshold_temp
    m_hot = X_te['t2m'] >= threshold_temp
    
    # Сбор данных для таблицы
    res = {
        "District": dist,
        "Total_Obs": len(test_subset),
        "Cold_Fires_Total": y_te[m_cold].sum(),
        "Cold_TP": confusion_matrix(y_te[m_cold], preds[m_cold], labels=[0,1])[1,1] if y_te[m_cold].sum() > 0 else 0,
        "Cold_FN": confusion_matrix(y_te[m_cold], preds[m_cold], labels=[0,1])[1,0] if y_te[m_cold].sum() > 0 else 0,
        "Recall_Cold": recall_score(y_te[m_cold], preds[m_cold], zero_division=0),
        "Hot_Fires_Total": y_te[m_hot].sum(),
        "Hot_TP": confusion_matrix(y_te[m_hot], preds[m_hot], labels=[0,1])[1,1] if y_te[m_hot].sum() > 0 else 0,
        "Hot_FN": confusion_matrix(y_te[m_hot], preds[m_hot], labels=[0,1])[1,0] if y_te[m_hot].sum() > 0 else 0,
        "Recall_Hot": recall_score(y_te[m_hot], preds[m_hot], zero_division=0)
    }
    res["Bias_Gap"] = res["Recall_Hot"] - res["Recall_Cold"]
    results_list.append(res)

# Формируем финальную таблицу
final_report = pd.DataFrame(results_list)

print("\n--- FINAL STABILITY REPORT (FOCAL LOSS) ---")
print(final_report.to_string(index=False))

final_report.to_csv("fire_bias_stability_report.csv", index=False)