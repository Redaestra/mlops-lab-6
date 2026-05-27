import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import json

print("Загрузка данных")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')

print("Очистка данных")
mean = df['fixed acidity'].mean()
std = df['fixed acidity'].std()
df_cleaned = df[(df['fixed acidity'] >= mean - 3 * std) & (df['fixed acidity'] <= mean + 3 * std)].copy()

print("Генерация новых признаков")
df_cleaned['total_acidity'] = df_cleaned['fixed acidity'] + df_cleaned['volatile acidity']
df_cleaned['is_good'] = (df_cleaned['quality'] > 5).astype(int)

features = ['total_acidity', 'citric acid', 'residual sugar', 'chlorides', 
            'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

X = df_cleaned[features]
y = df_cleaned['is_good']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Обучение модели с GridSearchCV")
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(random_state=42))
])

param_grid = {
    'rf__n_estimators': [50, 100],
    'rf__max_depth': [None, 5, 10]
}

grid = GridSearchCV(pipe, param_grid, cv=3, n_jobs=-1, scoring='accuracy')
grid.fit(X_train, y_train)

print(f"Лучшие параметры: {grid.best_params_}")
print(f"Точность (Accuracy) на тесте: {grid.score(X_test, y_test):.2f}")

print("Сохранение модели")
joblib.dump(grid.best_estimator_, "wine_model.joblib")

print("Сохранение выборки для автотестов")
test_sample = X_test.sample(5, random_state=42).copy()
original_test_rows = df_cleaned.loc[test_sample.index]

columns_for_api = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 
    'density', 'pH', 'sulphates', 'alcohol'
]
api_sample = original_test_rows[columns_for_api].copy()
api_sample.columns = [col.replace(' ', '_') for col in api_sample.columns]
api_sample.to_json("test_sample.json", orient="records")
print("Данные для тестов сохранены в test_sample.json")