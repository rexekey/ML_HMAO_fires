import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, f1_score,
    recall_score, precision_score, confusion_matrix,
    matthews_corrcoef, auc
)

# ============================= CONFIG =============================
DATA_PATH = "./data/HMAO_wildfire_dataset.csv"
RANDOM_STATE = 42
SAMPLE_SIZE_SHAP = 400          # уменьши, если медленно
SAVE_PLOTS = True
PLOT_DPI = 300
TEMP_THRESHOLD_DEFAULT = 286.87  # БАГ ФИКС: Базовый порог (в Кельвинах) до обучения модели

# ============================= LOAD DATA =============================
print("📥 Загрузка данных...")
df = pd.read_csv(DATA_PATH, parse_dates=["date"], low_memory=False)

# Базовая очистка
df = df.drop(columns=['fire_lats', 'fire_lons'], errors='ignore')
df["dominant_daynight"] = df["dominant_daynight"].map({'D': 0, 'N': 1}).fillna(0).astype(int)

# ============================= FEATURE ENGINEERING =============================
print("🔧 Feature Engineering...")
df = df.sort_values(["grid_id", "date"])

# Метео + взаимодействия
df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)
df["rh_deficit"] = df["t2m"] - df["d2m"]
df["storm_potential"] = df["cape"] / (np.abs(df["cin"]) + 1.0)
df["wind_dryness"] = df["wind_speed"] * df["rh_deficit"]
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

# Скользящие статистики (только прошлое)
for window, col, agg in [
    (3, "wind_speed", "mean"),
    (7, "t2m", "mean"),
    (7, "rh_deficit", "mean"),
    (5, "tp", "sum")
]:
    df[f"{col}_{window}d_{agg}"] = (
        df.groupby("grid_id")[col]
        .shift(1)
        .rolling(window, min_periods=1)
        .agg(agg)
        .reset_index(level=0, drop=True)
    )

# История пожаров
for days in [7, 30, 365]:
    df[f"fire_last_{days}d"] = (
        df.groupby("grid_id")["fire_occurred"]
        .shift(1)
        .rolling(days, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
df["fire_last_7d_smooth"] = df.groupby("grid_id")["fire_last_7d"].transform(
    lambda x: x.rolling(7, min_periods=1).mean()
)

# Новые признаки
df['t2m_rh_inter'] = df['t2m'] * df['rh_deficit']
df['wind_rh'] = df['wind_speed'] * df['rh_deficit']
# БАГ ФИКС: Используем дефолтный порог, так как динамический определится только ПОСЛЕ обучения модели
df['cold_dry'] = np.maximum(0, TEMP_THRESHOLD_DEFAULT - df['t2m']) * df['rh_deficit']   
df['skt_t2m_diff'] = df['skt'] - df['t2m']

# БАГ ФИКС: Добавлен .reset_index(level=0, drop=True) для корректного выравнивания индексов в Pandas
df['drought_14d'] = df.groupby('grid_id')['tp'].shift(1).rolling(14).sum().reset_index(level=0, drop=True)
df['dry_days'] = (
    df.groupby('grid_id')['tp'].shift(1)
    .rolling(30)
    .apply(lambda x: (x < 0.1).sum(), raw=True) # raw=True ускоряет расчет в разы
    .reset_index(level=0, drop=True)
)

# ============================= FEATURES LIST =============================
# БАГ ФИКС: Добавлены созданные выше признаки, которые ранее игнорировались моделью
features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density','wind_speed',
    'wind_speed_3d_mean','t2m_7d_mean','rh_deficit_7d_mean','tp_5d_sum',
    'fire_last_7d_smooth','fire_last_30d','fire_last_365d',
    'rh_deficit', 'storm_potential', 'wind_dryness', 'is_weekend',
    't2m_rh_inter', 'wind_rh', 'cold_dry', 'skt_t2m_diff', 'drought_14d', 'dry_days'
]

# Отбор фич
important_features = [
    't2m', 'skt', 'rh_deficit', 'wind_speed', 'wind_dryness',
    'road_density', 'fire_last_7d_smooth', 'fire_last_365d',
    't2m_rh_inter', 'cold_dry', 'skt_t2m_diff', 'storm_potential',
    'tp_5d_sum', 'rh_deficit_7d_mean'
]

# Можно добавить month и season
df['month'] = df['date'].dt.month
df['is_spring'] = df['month'].isin([4,5]).astype(int)

features += ['month', 'is_spring']

# ============================= TEMPORAL SPLIT =============================
train = df[df["date"].dt.year <= 2017]
val = df[(df["date"].dt.year >= 2018) & (df["date"].dt.year <= 2020)]
test = df[df["date"].dt.year >= 2021]

X_train, y_train = train[features], train["fire_occurred"]
X_val, y_val = val[features], val["fire_occurred"]
X_test, y_test = test[features], test["fire_occurred"]

# ============================= BASELINE MODEL =============================
print("\n🚀 Обучение XGBoost (logistic + scale_pos_weight)...")

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=1000,
    max_depth=6,              # Уменьшим с 7 до 6, чтобы снизить переобучение на истории
    learning_rate=0.03,       # Чуть плавнее шаг
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=15,      # Защита от изоляции мелкого шума (было 3 — слишком мало для 2.9 млн строк)
    gamma=1.0,                # Выше консервативность сплитов
    objective='binary:logistic',
    
    # КРИТИЧЕСКИЕ ИЗМЕНЕНИЯ ТУТ:
    scale_pos_weight=115.5,    
    max_delta_step=1,         # Помогает при сильном дисбалансе классов удерживать шаг обновления
    
    reg_lambda=5.0,           # Усиливаем L2
    reg_alpha=1.0,            # Усиливаем L1
    eval_metric='aucpr',
    n_jobs=-1,
    random_state=42,
    device='cuda',
    early_stopping_rounds=50,
    tree_method='hist'
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)
print("✅ Модель обучена")

# ============================= DYNAMIC COLD THRESHOLD =============================
print("\n🔍 Поиск оптимального температурного порога...")

booster = model.get_booster()
trees_df = booster.trees_to_dataframe()

t2m_splits = trees_df[trees_df["Feature"] == "t2m"].copy()
if not t2m_splits.empty:
    best_split = t2m_splits.sort_values("Gain", ascending=False)["Split"].iloc[0]
    TEMP_THRESHOLD = best_split
    print(f"🎯 Динамический порог холодных пожаров: {TEMP_THRESHOLD:.2f} K "
          f"({TEMP_THRESHOLD-273.15:.1f}°C) — из лучшего сплита")
else:
    TEMP_THRESHOLD = TEMP_THRESHOLD_DEFAULT
    print(f"⚠️ Не найден сплит по t2m, используем fallback {TEMP_THRESHOLD}K")

# ============================= COLD FIRES DISTRIBUTION =============================
def analyze_cold_fires(df_split, name):
    total = len(df_split)
    fires = df_split['fire_occurred'].sum()
    cold_fires = df_split[(df_split['fire_occurred'] == 1) & (df_split['t2m'] < TEMP_THRESHOLD)]
    
    print(f"\n--- {name} ---")
    print(f"Всего строк: {total:,} | Пожаров: {fires} ({fires/total*100:.3f}%)")
    if fires > 0:
        print(f"Холодных пожаров (< {TEMP_THRESHOLD-273.15:.1f}°C): "
              f"{len(cold_fires)} ({len(cold_fires)/fires*100:.1f}%)")

analyze_cold_fires(train, "TRAIN")
analyze_cold_fires(val, "VALIDATION")
analyze_cold_fires(test, "TEST")

# ============================= GAIN ANALYSIS =============================
print("\n📊 ТОП сплитов по температуре:")
t2m_top = t2m_splits.sort_values("Gain", ascending=False).head(10)
print(t2m_top[['Tree', 'Node', 'Split', 'Gain']].round(2))

# ============================= EVALUATION ON VAL =============================
print("\n📈 Оценка на валидации...")

y_proba_val = model.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_val, y_proba_val)

# БАГ ФИКС: Срез [:-1], так как precision и recall на один элемент длиннее, чем thresholds.
# Без этого np.argmax мог выдать индекс последнего элемента, вызвав IndexError при обращении к thresholds.
f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
best_idx = np.argmax(f1_scores)
chosen_threshold = thresholds[best_idx]

print(f"Выбранный threshold: {chosen_threshold:.4f}")
print(f"Recall: {recall_score(y_val, y_proba_val >= chosen_threshold):.4f}")
print(f"Precision: {precision_score(y_val, y_proba_val >= chosen_threshold):.4f}")
print(f"PR-AUC: {auc(recall, precision):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_val, y_proba_val):.4f}")

# ============================= ERROR ANALYSIS =============================
y_proba_test = model.predict_proba(X_test)[:, 1]
y_pred_test = (y_proba_test >= chosen_threshold).astype(int)

test_reset = test.reset_index(drop=True)
errors = test_reset.copy()
errors["y_true"] = y_test.values
errors["y_pred"] = y_pred_test
errors["y_prob"] = y_proba_test

fn = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 0)]
tp = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 1)]

print(f"\nFN: {len(fn)} | TP: {len(tp)} | Recall на test: {len(tp)/(len(tp)+len(fn)):.3f}")

print("\n=== Средние значения фич (TP vs FN) ===")
important_features = ["t2m", "rh_deficit", "wind_dryness", "road_density", "fire_last_7d_smooth"]
print("True Positives:\n", tp[important_features].mean().round(3))
print("False Negatives:\n", fn[important_features].mean().round(3))

# ============================= SHAP ANALYSIS =============================
print("\n🧠 SHAP анализ (может занять время)...")

# Переводим модель на CPU (XGBoost + SHAP на GPU иногда ведут себя нестабильно)
model.set_params(device='cpu')

# Определяем cold и hot зоны на тесте
test_cold = test[test["t2m"] < TEMP_THRESHOLD].copy()
test_hot = test[test["t2m"] >= TEMP_THRESHOLD].copy()

explainer = shap.TreeExplainer(model)

# 1. Глобальный SHAP
X_sample = X_test.sample(n=min(SAMPLE_SIZE_SHAP, len(X_test)), random_state=42)
shap_values_global = explainer(X_sample, check_additivity=False)

print("Глобальный SHAP посчитан.")
shap.summary_plot(shap_values_global, X_sample, show=False)
plt.savefig("shap_summary.png", dpi=300, bbox_inches='tight')
plt.close()

# 2. Cold vs Hot
print("Считаем SHAP для Cold и Hot режимов...")

X_cold_sample = test_cold[features].sample(n=min(250, len(test_cold)), random_state=42)
X_hot_sample = test_hot[features].sample(n=min(250, len(test_hot)), random_state=42)

shap_cold = explainer(X_cold_sample, check_additivity=False)
shap_hot = explainer(X_hot_sample, check_additivity=False)

# Визуализация
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
# БАГ ФИКС: Для передачи осей в новые версии SHAP используется ax=axes[0]
shap.plots.bar(shap_cold, max_display=15, show=False, ax=axes[0])
axes[0].set_title(f"SHAP Importance — Cold Regime (< {TEMP_THRESHOLD-273.15:.1f}°C)")

shap.plots.bar(shap_hot, max_display=15, show=False, ax=axes[1])
axes[1].set_title("SHAP Importance — Hot Regime")

plt.tight_layout()
plt.savefig("shap_cold_vs_hot.png", dpi=300, bbox_inches='tight')
plt.show()

# Топ признаки
def get_top_features(shap_obj, feature_names, top_n=8):
    vals = np.abs(shap_obj.values).mean(axis=0)
    return pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': vals
    }).sort_values('mean_abs_shap', ascending=False).head(top_n)

print("\n🔥 ТОП-8 признаков в COLD режиме:")
print(get_top_features(shap_cold, features))

print("\n🔥 ТОП-8 признаков в HOT режиме:")
print(get_top_features(shap_hot, features))

print("\n✅ Скрипт завершён. Основные результаты выше.")
print(scale_pos_weight)