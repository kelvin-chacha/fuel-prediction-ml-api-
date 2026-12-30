import os
import joblib
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

BASE_DATA = 'fuel_data.csv'
NEW_DATA = 'new_trips.csv'
MODEL_PATH = 'fuel_model.pkl'
MIN_NEW_ROWS = 5  # Kwenye uzalishaji weka 500; hapa tumeweka 5 ili uweze kuijaribu haraka

print(f"[{datetime.now()}] Inakagua kama kuna data mpya za kujifunza...")

if not os.path.exists(NEW_DATA):
    print("Hakuna data mpya (new_trips.csv haipo). Mafunzo yamesitishwa.")
    exit()

df_new = pd.read_csv(NEW_DATA)
if len(df_new) < MIN_NEW_ROWS:
    print(f"Data mpya ni {len(df_new)} tu (zinahitajika angalau {MIN_NEW_ROWS}). Subiri ziongezeke.")
    exit()

print(f"Zimepatikana rekodi mpya {len(df_new)}! Inaanza kujifunza upya...")

# 1. Unganisha data za zamani na mpya
df_base = pd.read_csv(BASE_DATA)
df_combined = pd.concat([df_base, df_new], ignore_index=True).drop_duplicates()

X = df_combined[['umbali_km', 'uzito_tani', 'mwendokasi_wastani', 'aina_ya_barabara']]
y = df_combined['mafuta_lita']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Pima Model ya Zamani (Champion) kwenye mtihani mpya
champion_model = joblib.load(MODEL_PATH)
champion_error = mean_absolute_error(y_test, champion_model.predict(X_test))

# 3. Jenga na Fundisha Model Mpya (Challenger)
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['aina_ya_barabara']),
        ('num', Pipeline([
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('scaler', StandardScaler())
        ]), ['umbali_km', 'uzito_tani', 'mwendokasi_wastani'])
    ]
)

challenger_model = Pipeline(steps=[
    ('prep', preprocessor),
    ('stack', StackingRegressor(
        estimators=[
            ('math_model', Ridge(alpha=1.0)),
            ('tree_model', RandomForestRegressor(n_estimators=20, max_depth=8, random_state=42, n_jobs=-1))
        ],
        final_estimator=Ridge()
    ))
])

challenger_model.fit(X_train, y_train)
challenger_error = mean_absolute_error(y_test, challenger_model.predict(X_test))

print(f"Kosa la Model ya Zamani (Champion): Lita {champion_error:.3f}")
print(f"Kosa la Model Mpya (Challenger):    Lita {challenger_error:.3f}")

# 4. Amua kama tubadilishe model (Champion vs Challenger)
if challenger_error <= champion_error + 0.2:
    # Hifadhi data mpya kwenye msingi mkuu, sasisha model, na futa file la muda
    df_combined.to_csv(BASE_DATA, index=False)
    joblib.dump(challenger_model, MODEL_PATH, compress=3)
    os.remove(NEW_DATA)
    print("✅ MAFANIKIO: Model mpya imeshinda na imechukua nafasi!")
else:
    print("⚠️ IMEKATALIWA: Data mpya zimeharibu usahihi wa model. Model ya zamani imebaki.")
