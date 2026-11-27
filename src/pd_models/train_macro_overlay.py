# линейная регрессия для прогноза макро-факторов (используем в стаккинге - связка катбуста и регрессии)

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

print("Обучаю макро-модель (Macro Overlay)...")
train = pd.read_csv(PROCESSED_DIR / "train_fe.csv")

# Группируем по месяцам: считаем средний факт дефолта и средние макро-факторы
monthly_data = train.groupby('issue_date').agg({
    'TARGET': 'mean', # Фактическая доля дефолтов
    'repo_rate': 'mean',
    'vix': 'mean',
    'unemployment': 'mean'
}).reset_index()

# Обучаем Линейную Регрессию: Дефолты ~ Ставка + VIX + Безработица
X = monthly_data[['repo_rate', 'vix', 'unemployment']]
y = monthly_data['TARGET']

macro_model = LinearRegression()
macro_model.fit(X, y)

print(f"Коэффициенты: {macro_model.coef_}")
print(f"База: {macro_model.intercept_}")

import joblib
joblib.dump(macro_model, MODELS_DIR / "macro_overlay.pkl")
print("Макро-модель сохранена: macro_overlay.pkl")