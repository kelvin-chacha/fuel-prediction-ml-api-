import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

df = pd.read_csv('fuel_data.csv')
X = df[['umbali_km', 'uzito_tani', 'mwendokasi_wastani', 'aina_ya_barabara']]
y = df['mafuta_lita']

# 1. Maandalizi ya namba na maandishi
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), ['aina_ya_barabara']),
        ('num', Pipeline([
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('scaler', StandardScaler())
        ]), ['umbali_km', 'uzito_tani', 'mwendokasi_wastani'])
    ]
)

# 2. UNGANISHA ALGORITHIMU MBILI ZIWE MODEL MOJA YENYE AKILI
estimators = [
    ('math_model', Ridge(alpha=1.0)),  # Inaelewa hesabu zinazokua bila limit
    ('tree_model', RandomForestRegressor(n_estimators=20, max_depth=8, random_state=42, n_jobs=-1)) # Inaelewa mazingira magumu
]

smart_model = Pipeline(steps=[
    ('prep', preprocessor),
    ('stack', StackingRegressor(estimators=estimators, final_estimator=Ridge()))
])

print("Inafundisha Smart Hybrid Model...")
smart_model.fit(X, y)
joblib.dump(smart_model, 'fuel_model.pkl', compress=3)

# 3. TEST PAPO HAPO KWA TANI 20 (NJE YA MIPAKA YA AWALI)
test_kubwa = pd.DataFrame([{
    'umbali_km': 100,
    'uzito_tani': 20,
    'mwendokasi_wastani': 90,
    'aina_ya_barabara': 'vumbi'
}])

jibu = smart_model.predict(test_kubwa)[0]
print(f"\n--> Safari ya 100km, Tani 20, Vumbi: Sasa inatabiri Lita {jibu:.2f} (badala ya kukwama kwenye 30.80)!")
