import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

# ── Generate synthetic dataset ──────────────────────────────────────────────
np.random.seed(42)
n = 1000

genders          = np.random.choice(['male', 'female'], n)
ethnicities      = np.random.choice(['group A','group B','group C','group D','group E'], n)
parental_edu     = np.random.choice(
    ["some high school","high school","some college",
     "associate's degree","bachelor's degree","master's degree"], n)
lunch            = np.random.choice(['standard','free/reduced'], n)
test_prep        = np.random.choice(['none','completed'], n)
reading_score    = np.random.randint(20, 100, n)
writing_score    = np.random.randint(20, 100, n)

# Math score influenced by other scores + features
math_score = (
    0.5 * reading_score
    + 0.4 * writing_score
    + np.where(test_prep == 'completed', 8, 0)
    + np.where(lunch == 'standard', 5, 0)
    + np.random.randint(-10, 10, n)
).clip(0, 100).astype(int)

df = pd.DataFrame({
    'gender': genders,
    'race_ethnicity': ethnicities,
    'parental_level_of_education': parental_edu,
    'lunch': lunch,
    'test_preparation_course': test_prep,
    'reading_score': reading_score,
    'writing_score': writing_score,
    'math_score': math_score
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/students.csv', index=False)
print(f"✅ Dataset created: {df.shape}")

# ── Encode & train ───────────────────────────────────────────────────────────
encoders = {}
cat_cols = ['gender','race_ethnicity','parental_level_of_education','lunch','test_preparation_course']

df_enc = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    encoders[col] = le

X = df_enc.drop('math_score', axis=1)
y = df_enc['math_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
r2     = r2_score(y_test, y_pred)

print(f"✅ Model trained — MAE: {mae:.2f} | R²: {r2:.4f}")

# ── Save artifacts ───────────────────────────────────────────────────────────
with open('model.pkl',    'wb') as f: pickle.dump(model,    f)
with open('encoders.pkl', 'wb') as f: pickle.dump(encoders, f)
with open('columns.pkl',  'wb') as f: pickle.dump(list(X.columns), f)
with open('metrics.pkl',  'wb') as f: pickle.dump({'mae': mae, 'r2': r2, 'n_train': len(X_train), 'n_test': len(X_test)}, f)

print("✅ Saved: model.pkl | encoders.pkl | columns.pkl | metrics.pkl")
