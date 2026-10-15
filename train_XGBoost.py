import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, f1_score, recall_score, precision_score, confusion_matrix, matthews_corrcoef, auc
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
import shap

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
    'rh_deficit', 'storm_potential', 'wind_dryness', 'is_weekend', 'rh_deficit_7d_mean','share_10','share_20','share_30','share_90','share_114','share_112','share_100','share_40'
]

# -----------------------------
# Train / Validation / Test split
# -----------------------------
train = df[df["date"].dt.year <= 2017]
val = df[(df["date"].dt.year >= 2018) & (df["date"].dt.year <= 2020)]
test = df[df["date"].dt.year >= 2021]
X_train = train[features]
y_train = train["fire_occurred"]
X_val = val[features]
y_val = val["fire_occurred"]
X_test = test[features]
y_test = test["fire_occurred"]

# -----------------------------
# АНАЛИЗ РАСПРЕДЕЛЕНИЯ ХОЛОДНЫХ ПОЖАРОВ (Порог 18°C)
# -----------------------------
print("\n📊 ПРОВЕРКА ДАТАСЕТА НА ХОЛОДНЫЕ ПОЖАРЫ (Порог 18°C / 291.15 K):")

def analyze_split_fires(df_split, split_name):
    total_rows = len(df_split)
    total_fires = df_split['fire_occurred'].sum()
    
    # Считаем только строки, где РЕАЛЬНО был пожар
    fires_only = df_split[df_split['fire_occurred'] == 1]
    
    # Делим пожары по порогу 18 градусов (291.15 Кельвина)
    cold_fires = fires_only[fires_only['t2m'] < 286.87]
    hot_fires = fires_only[fires_only['t2m'] >= 286.87]
    
    cnt_cold = len(cold_fires)
    cnt_hot = len(hot_fires)
    
    print(f"\n--- Выборка: {split_name.upper()} ---")
    print(f"Всего строк в сплите: {total_rows}")
    print(f"Всего реальных пожаров: {total_fires} ({(total_fires/total_rows)*100:.3f}% от всех данных сплита)")
    if total_fires > 0:
        print(f"  ❄️ Холодных пожаров (<18°C): {cnt_cold} ({(cnt_cold/total_fires)*100:.2f}% от пожаров)")
        print(f"  ☀️ Горячих пожаров (>=18°C): {cnt_hot} ({(cnt_hot/total_fires)*100:.2f}% от пожаров)")
    else:
        print("  Пожары отсутствуют.")

analyze_split_fires(train, "Train (<=2017)")
analyze_split_fires(val, "Validation (2018-2020)")
analyze_split_fires(test, "Test (>=2021)")
print("-" * 50)

# -----------------------------
# Кастомный Focal Loss (Только статистический баланс)
# -----------------------------
def pure_focal_loss(y_true, y_pred):
    """
    Кастомный objective для XGBoost реализующий только Focal Loss.
    y_true: реальные метки классов (таргет)
    y_pred: сырые выходы деревьев (margins/logits) до применения сигмоиды
    """
    # 1. Переводим маргины в вероятности через сигмоиду
    p = 1.0 / (1.0 + np.exp(-y_pred))
    
    # p_t — это уверенность модели в правильном классе
    p_t = y_true * p + (1.0 - y_true) * (1.0 - p)
    
    # Стандартные параметры Focal Loss для сильного дисбаланса
    gamma = 2.0
    alpha = 0.25
    focal_weight = alpha * ((1.0 - p_t) ** gamma)
    
    # 2. Вычисляем градиент (первая производная)
    grad = focal_weight * (p - y_true)
    
    # 3. Вычисляем гессиан (вторая производная) с защитой от логарифма нуля
    pt_clipped = np.clip(p_t, 1e-7, 1.0)
    hess_modifier = 1.0 + gamma * p_t * (-np.log(pt_clipped))
    hess = focal_weight * hess_modifier * p * (1.0 - p)
    
    return grad, hess

# -----------------------------
# Обучение XGBoost с классическим LogLoss и весом класса 128
# -----------------------------
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()
xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    colsample_bynode=0.7,
    objective='binary:logistic',
    scale_pos_weight = scale_pos_weight,   
    reg_lambda=2.0,
    eval_metric='aucpr',         
    n_jobs=-1,
    random_state=42,
    device='gpu'                 # Если работаешь на GPU
)

print("Запуск обучения модели на logloss")
xgb_model.fit(X_train, y_train)
print("Модель успешно обучена!")

# =================================================================
# БЛОК ИЗВЛЕЧЕНИЯ GAIN И ТОЧНОГО ПОРОГА ДЛЯ T2M
# =================================================================

print("\n🔍 Извлекаем структуру деревьев для анализа Gain...")

# 1. Переводим деревья модели в удобный pandas DataFrame
booster = xgb_model.get_booster()  # используй xgb_focal или xgb_model, смотря какая обучена
trees_df = booster.trees_to_dataframe()

# 2. Фильтруем только те узлы, где разделение шло по температуре `t2m`
# И исключаем листовые узлы (где Feature == 'Leaf')
t2m_splits = trees_df[trees_df["Feature"] == "t2m"].copy()

if t2m_splits.empty:
    print("❌ Сплиты по фиче 't2m' не найдены. Проверь имя фичи в датасете.")
else:
    # 3. Сортируем сплиты по убыванию Gain (максимальная математическая выгода)
    t2m_splits_sorted = t2m_splits.sort_values(by="Gain", ascending=False).reset_index(drop=True)

    print("\n🔥 ТОП-15 СПЛИТОВ ПО ФИЧЕ 't2m' С МАКСИМАЛЬНЫМ GAIN:")
    print("-" * 65)
    # Форматируем вывод для удобства
    print(f"{'Tree ID':<10} | {'Node ID':<10} | {'Порог Split (Kelvin)':<22} | {'Значение Gain':<15}")
    print("-" * 65)
    
    for i in range(min(15, len(t2m_splits_sorted))):
        row = t2m_splits_sorted.iloc[i]
        print(f"{int(row['Tree']):<10} | {int(row['Node']):<10} | {row['Split']:<22.4f} | {row['Gain']:<15.2f}")
    print("-" * 65)

    # 4. Находим самый первый/главный сплит с максимальным Gain
    best_split = t2m_splits_sorted.iloc[0]["Split"]
    best_gain = t2m_splits_sorted.iloc[0]["Gain"]
    best_tree = t2m_splits_sorted.iloc[0]["Tree"]
    
    print(f"\n🎯 Абсолютный пик Gain зафиксирован в дереве №{int(best_tree)}.")
    print(f"Математически оптимальный порог разделения: {best_split:.2f} K (около {best_split - 273.15:.2f}°C)")
    print(f"Значение Gain в этой точке: {best_gain:.2f}")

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
thresholds_to_try = [best_f1_threshold, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

for th in thresholds_to_try:
    y_pred = (y_proba >= th).astype(int)
    print(f"\nThreshold: {th}")
    print("Recall:", recall_score(y_val, y_pred))
    print("Precision:", precision_score(y_val, y_pred))
    print("F1:", f1_score(y_val, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))

# Метрики (ИСПРАВЛЕНО: убран хардкод 0.95)
# -----------------------------
# Автоматически берем лучший порог, который нашла precision_recall_curve на валидации
chosen_threshold = best_f1_threshold
print(f"\nДинамически выбран порог для финального анализа: {chosen_threshold:.4f}")

y_pred_final = (y_proba >= chosen_threshold).astype(int)
metrics = {
    "ROC-AUC": roc_auc_score(y_val, y_proba),
    "PR-AUC": auc(recall, precision),
    "Recall": recall_score(y_val, y_pred_final),
    "Precision": precision_score(y_val, y_pred_final),
    "F1": f1_score(y_val, y_pred_final),
    "MCC": matthews_corrcoef(y_val, y_pred_final)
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

# -----------------------------
# SHAP анализ
# -----------------------------
# 1. УМЕНЬШАЕМ выборку (ключ к выживанию)
sample_size = 500  # если будет лагать → 300
X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=42)

# 2. Быстрый explainer (новый API)
explainer = shap.Explainer(xgb_model, X_sample)

# 3. СЧИТАЕМ SHAP ОДИН РАЗ (важно!)
shap_values = explainer(X_sample)

# -----------------------------
# 1. Средняя SHAP важность
# -----------------------------
shap_values_array = shap_values.values  # (samples, features)

shap.dependence_plot("t2m", shap_values_array, X_sample, interaction_index="rh_deficit")

importance = np.abs(shap_values_array).mean(axis=0)

feature_importance = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_abs_shap": importance
})

# сортировка
feature_importance = feature_importance.sort_values(
    by="mean_abs_shap",
    ascending=False
).reset_index(drop=True)

# -----------------------------
# 2. Нормализация в проценты
# -----------------------------
feature_importance["importance_pct"] = (
    feature_importance["mean_abs_shap"] /
    feature_importance["mean_abs_shap"].sum()
) * 100

# -----------------------------
# 3. ТОП-15 признаков
# -----------------------------
print("\n🔥 TOP-15 FEATURES BY SHAP IMPORTANCE:\n")
print(feature_importance.head(15))

# -----------------------------
# 4. Сводка (очень полезно для статьи)
# -----------------------------
top5_share = feature_importance.head(5)["importance_pct"].sum()
top10_share = feature_importance.head(10)["importance_pct"].sum()

print("\n📊 SUMMARY:")
print(f"Top-5 features explain: {top5_share:.2f}% of model decisions")
print(f"Top-10 features explain: {top10_share:.2f}% of model decisions")

# -----------------------------
# 5. Группировка по типам (очень мощно для paper)
# -----------------------------
climate = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx',
    'tp','cp','lsp','mxtpr','fg10','wind_speed','wind_3d_mean',
    'temp_7d_mean','rain_5d_sum'
]

vegetation = ['cvh','cvl','tvh','tvl','lai_hv','lai_lv','cl']

anthropogenic = ['road_density']

history = ['fire_last_7d_smooth','fire_last_30d','fire_last_year']

def group_importance(group):
    return feature_importance[
        feature_importance["feature"].isin(group)
    ]["importance_pct"].sum()

groups = pd.DataFrame({
    "group": ["climate", "vegetation", "anthropogenic", "fire_history"],
    "importance_%": [
        group_importance(climate),
        group_importance(vegetation),
        group_importance(anthropogenic),
        group_importance(history)
    ]
})

print("\n🌍 GROUP IMPORTANCE:")
print(groups.sort_values("importance_%", ascending=False))

# АНАЛИЗ ОШИБОК (НА TEST!)
y_proba_test = xgb_model.predict_proba(X_test)[:, 1]
y_pred_test = (y_proba_test >= chosen_threshold).astype(int) # Теперь считает по честному порогу

X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

errors = X_test.copy()
errors["y_true"] = y_test
errors["y_pred"] = y_pred_test
errors["y_prob"] = y_proba_test

fn = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 0)]
tp = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 1)]

print("FN:", len(fn), "TP:", len(tp))

# -----------------------------
# СРАВНЕНИЕ ФИЧ
# -----------------------------
important_features = [
    "t2m", "d2m", "wind_speed",
    "rain_5d_sum", "fire_last_7d_smooth", "road_density"
]

print("\n=== TRUE POSITIVES (пойманные пожары) ===")
print(tp[important_features].mean())

print("\n=== FALSE NEGATIVES (пропущенные пожары) ===")
print(fn[important_features].mean())

# =================================================================
# ФИНАЛЬНЫЙ БЛОК: ИНДЕКСЫ, СРАВНЕНИЕ И ГРАФИКИ (ЗАМЕНИТЬ ИМ ВСЁ В КОНЦЕ)
# =================================================================

import matplotlib.pyplot as plt
import shap

# 1. Считаем индексы (Нестеров и Канадский FWI)
print("\nРассчитываем финальные индексы (Nesterov, FWI)...")

def calculate_fire_indices(group):
    group = group.sort_values('date')
    t_c = group['t2m'] - 273.15
    td_c = group['d2m'] - 273.15
    precip = group['tp'] * 1000  # мм
    wind_kmh = group['wind_speed'] * 3.6 # км/ч для канадских формул
    
    # Индекс Нестерова
    ni_list = []
    current_ni = 0
    for i in range(len(group)):
        if precip.iloc[i] > 3.0: 
            current_ni = 0
        else:
            val = t_c.iloc[i] * (t_c.iloc[i] - td_c.iloc[i])
            current_ni += max(0, val)
        ni_list.append(current_ni)
    group['nesterov_index'] = ni_list
    
    # Канадский прокси (ISI - Initial Spread Index + FWI прокси)
    rh_deficit = group['t2m'] - group['d2m']
    group['isi_proxy'] = np.exp(0.05039 * wind_kmh) * rh_deficit
    # FWI - это комбинация скорости распространения и запаса топлива (сухости)
    group['fwi_proxy'] = group['isi_proxy'] * (group['nesterov_index'] ** 0.5)
    return group

df = df.groupby('grid_id', group_keys=False).apply(calculate_fire_indices)

# Обновляем тестовые выборки
test = df[df["date"].dt.year >= 2021].copy()
temp_threshold_k = 18 + 273.15
test_cold = test[test["t2m"] < temp_threshold_k].copy()
test_hot = test[test["t2m"] >= temp_threshold_k].copy()

# 2. Функция для вывода цифр по PR-AUC, TP, FN
def run_final_comparison(data_slice, name="Test"):
    X = data_slice[features]
    y = data_slice["fire_occurred"]
    
    # Модель
    y_prob_xgb = xgb_model.predict_proba(X)[:, 1]
    
    # Нормализуем индексы для честного PR-AUC
    def norm(s): return (s - s.min()) / (s.max() - s.min() + 1e-10)
    y_prob_nest = norm(data_slice['nesterov_index'])
    y_prob_fwi = norm(data_slice['fwi_proxy'])
    
    # Считаем PR-AUC
    def get_auc(true, prob):
        p, r, _ = precision_recall_curve(true, prob)
        return auc(r, p)

    print(f"\n--- {name.upper()} ---")
    print(f"XGBoost PR-AUC: {get_auc(y, y_prob_xgb):.4f}")
    print(f"Nesterov PR-AUC: {get_auc(y, y_prob_nest):.4f}")
    print(f"FWI Proxy PR-AUC: {get_auc(y, y_prob_fwi):.4f}")
    
    # Матрица для XGBoost (используем твой порог 0.85)
    y_pred = (y_prob_xgb >= 0.85).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    print(f"XGBoost Stats: TP={tp}, FN={fn}, F1={f1_score(y, y_pred):.4f}")

run_final_comparison(test, "Full Test")
run_final_comparison(test_cold, "Cold Slice (<18C)")

# -----------------------------
# ИСПРАВЛЕННЫЙ И ОПТИМИЗИРОВАННЫЙ SHAP
# -----------------------------
print("\nРисуем SHAP графики (это может занять до 2 минут)...")

# 1. Переводим модель на CPU для стабильности SHAP
xgb_model.set_params(device='cpu')

# 2. Уменьшаем выборку для теста (если сработает быстро — увеличишь до 400)
sample_size = 200 
X_cold_sample = test_cold[features].sample(min(sample_size, len(test_cold)), random_state=42)
X_hot_sample = test_hot[features].sample(min(sample_size, len(test_hot)), random_state=42)

# 3. Инициализируем эксплейнер
explainer = shap.TreeExplainer(xgb_model)

# 4. Считаем значения (без проверки аддитивности)
print("...считаем значения для холодных дней")
shap_values_cold = explainer(X_cold_sample, check_additivity=False)
print("...считаем значения для жарких дней")
shap_values_hot = explainer(X_hot_sample, check_additivity=False)

# 5. Визуализация
plt.figure(figsize=(16, 10))

plt.subplot(1, 2, 1)
plt.title("Importance: COLD (<18°C)")
shap.plots.bar(shap_values_cold, show=False, max_display=15)

plt.subplot(1, 2, 2)
plt.title("Importance: HOT (>=18°C)")
shap.plots.bar(shap_values_hot, show=False, max_display=15)

plt.tight_layout()

# ВМЕСТО plt.show() используем сохранение, чтобы скрипт не висел
plot_path = "fire_shap_comparison.png"
plt.savefig(plot_path, dpi=300)
print(f"\n✅ ГРАФИКИ СОХРАНЕНЫ В ФАЙЛ: {plot_path}")

# Если ты в VS Code и хочешь видеть график сразу:
plt.show() 

print("\n🚀 Всё готово! Скрипт полностью завершен.")

def get_top_features(shap_vals, feat_names, top_n=5):
    vals = np.abs(shap_vals.values).mean(0)
    return pd.DataFrame({'feature': feat_names, 'importance': vals}).sort_values(by='importance', ascending=False).head(top_n)


top_cold = get_top_features(shap_values_cold, features)
top_hot = get_top_features(shap_values_hot, features)

print("\n🔥 ТОП-5 ПРИЗНАКОВ ПРИ ХОЛОДЕ:")
print(top_cold)
print("\n☀️ ТОП-5 ПРИЗНАКОВ ПРИ ЖАРЕ:")
print(top_hot)

import pandas as pd

# Константа порога (291.15 K = 18 C)
THRESHOLD_K = 291.15

# 1. Делим на две зоны: Холод и Жара
cold_zone = test[test['t2m'] < THRESHOLD_K]
hot_zone = test[test['t2m'] >= THRESHOLD_K]

def get_stats(df_slice, name, predictions):
    # df_slice — это твой кусочек (cold_zone или hot_zone)
    # predictions — это массив предсказаний (0 или 1) для этого конкретного куска
    
    total = len(df_slice)
    # Используем правильное имя колонки из твоего CSV
    fires = df_slice['fire_occurred'].sum() 
    
    # Чтобы посчитать пропуски (FN), нам нужно сравнить реальность с прогнозом
    # Создаем временную маску
    actual = df_slice['fire_occurred'].values
    fn = np.sum((actual == 1) & (predictions == 0))
    
    print(f"--- Статистика для зоны: {name} ---")
    print(f"Всего наблюдений: {total}")
    print(f"Реальных пожаров: {fires} ({fires/total*100:.2f}% от зоны)")
    if fires > 0:
        print(f"Пропущено пожаров (FN): {fn} ({fn/fires*100:.2f}% от пожаров в зоне)")
    else:
        print("Пожаров нет, нечего пропускать.")
    print("\n")

# ПЕРЕД ТЕМ КАК ВЫЗЫВАТЬ:
# Сначала нужно получить предсказания для каждого куска отдельно
y_prob_cold = xgb_model.predict_proba(test_cold[features])[:, 1]
y_pred_cold = (y_prob_cold >= 0.3).astype(int) # используй свой порог (0.95 или 0.85)

y_prob_hot = xgb_model.predict_proba(test_hot[features])[:, 1]
y_pred_hot = (y_prob_hot >= 0.3).astype(int)

# ТЕПЕРЬ ВЫЗЫВАЕМ:
get_stats(test_cold, "ХОЛОД (< 18°C)", y_pred_cold)
get_stats(test_hot, "ЖАРА (>= 18°C)", y_pred_hot)

# Посмотрим вклад холодных пожаров в общий котел
total_fires = test['fire_occurred'].sum()
cold_fires = cold_zone['fire_occurred'].sum()
print(f"Доля холодных пожаров от всех пожаров: {cold_fires/total_fires*100:.2f}%")

# Смотрим, в какие месяцы горят эти "холодные" пожары
cold_fires_months = test_cold[test_cold['fire_occurred'] == 1]['date'].dt.month.value_counts().sort_index()
print("Месяцы 'холодных' пожаров:")
print(cold_fires_months)