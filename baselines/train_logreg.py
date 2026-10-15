import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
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

# 4. Масштабирование (ОБЯЗАТЕЛЬНО для логистической регрессии)
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_test_cold_scaled = scaler.transform(X_test_cold)

# 5. Обучение
print("Training Logistic Regression...")
# class_weight='balanced' автоматически подставит веса ~ 1:128
model = LogisticRegression(
    class_weight='balanced', 
    max_iter=1000,           # увеличил, т.к. данных много, может долго сходиться
    n_jobs=-1,               # юзаем все ядра
    random_state=42,
    solver='saga'            # saga обычно быстрее на очень больших датасетах
)

model.fit(X_train_scaled, y_train)

# 6. Валидация
def evaluate_model(X, y, name="Test"):
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    
    pr_auc = average_precision_score(y, probs)
    recall = recall_score(y, preds)
    f1 = f1_score(y, preds)
    
    print(f"\n--- Metrics for {name} ---")
    print(f"PR-AUC (Average Precision): {pr_auc:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    # classification_report покажет precision/recall для каждого класса
    print(classification_report(y, preds))

evaluate_model(X_test_scaled, y_test, name="Full Test (2021+)")
evaluate_model(X_test_cold_scaled, y_test_cold, name="Cold Fires Test")

# 7. Сохранение
# joblib.dump(model, 'log_reg_baseline.pkl')
# joblib.dump(scaler, 'scaler.pkl')

# 1. Подготовка данных для SHAP
# На 8 млн строк SHAP упадет, берем сэмпл. 
# Лучше взять стратифицированную выборку (чтобы пожары не потерялись)
print("Preparing SHAP data...")
# Собираем тестовые данные обратно для удобства сэмплинга
X_test_df = pd.DataFrame(X_test_scaled, columns=features)
X_sample = X_test_df.sample(500, random_state=42) 

# 2. Инициализация Explainer
# Для линейных моделей в SHAP есть специальный LinearExplainer
explainer = shap.LinearExplainer(model, X_train_scaled, feature_perturbation="interventional")
shap_values = explainer.shap_values(X_sample)

# 3. Визуализация: Summary Plot (Общий вклад фичей)
print("Generating SHAP Summary Plot...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, feature_names=features, show=False)
plt.title("Global Feature Importance (Logistic Regression Baseline)")
plt.savefig('shap_summary_logreg.png', bbox_inches='tight', dpi=300)
plt.show()

# 4. Визуализация: Bar Plot (Среднее влияние по модулю)
plt.figure(figsize=(10, 6))
shap.plots.bar(explainer(X_sample), show=False)
plt.title("Mean SHAP Values (LogReg)")
plt.savefig('shap_bar_logreg.png', bbox_inches='tight', dpi=300)
plt.show()

# 5. Локальное объяснение для "холодного пожара"
# Возьмем один пример из test_cold, где модель предсказала пожар
print("Analyzing a single 'cold fire' prediction...")
X_cold_sample = pd.DataFrame(X_test_cold_scaled, columns=features).iloc[0:1]
shap_val_single = explainer(X_cold_sample)

plt.figure(figsize=(12, 4))
shap.plots.waterfall(shap_val_single[0], show=False)
plt.title("Waterfall plot for a specific Cold Fire prediction")
plt.savefig('shap_waterfall_cold_fire.png', bbox_inches='tight', dpi=300)
plt.show()