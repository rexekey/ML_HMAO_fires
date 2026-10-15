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

# -----------------------------
# Обновляем список фичей (ВАЖНО!)
# -----------------------------
features = [
    't2m','d2m','skt','u10','v10','cape','cin','kx','totalx','cvh','cvl','tvh','tvl',
    'lai_hv','lai_lv','cl','tp','cp','lsp','mxtpr','fg10',
    'water_ratio','wetland_ratio','road_density'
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
# Обучение XGBoost
# -----------------------------
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()  # дисбаланс классов
xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    colsample_bynode=0.7,
    scale_pos_weight=scale_pos_weight,
    reg_lambda=2.0,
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
# АНАЛИЗ ОШИБОК (НА TEST!)
# -----------------------------

# ПЕРЕСЧИТЫВАЕМ ПРЕДСКАЗАНИЯ НА TEST
y_proba_test = xgb_model.predict_proba(X_test)[:, 1]
y_pred_test = (y_proba_test >= chosen_threshold).astype(int)

#  выравниваем индексы (на всякий случай)
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# собираем таблицу ошибок
errors = X_test.copy()
errors["y_true"] = y_test
errors["y_pred"] = y_pred_test
errors["y_prob"] = y_proba_test

# -----------------------------
# FN и TP
# -----------------------------
fn = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 0)]
tp = errors[(errors["y_true"] == 1) & (errors["y_pred"] == 1)]

print("FN:", len(fn), "TP:", len(tp))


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