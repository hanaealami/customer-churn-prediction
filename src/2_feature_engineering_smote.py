# ============================================================
# PROJE: Müşteri Kayıp (Churn) Tahmini
# ADIM 2: Feature Engineering & Encoding
# Not: Ölçekleme, eksik değer doldurma ve SMOTE burada DEĞİL, adım 3'te
# train/test ayrımından SONRA ve sadece eğitim verisine uygulanır (veri sızıntısını önlemek için).
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. TEMİZLENMİŞ VERİYİ YÜKLE
# ============================================================
df = pd.read_csv("churn_temiz.csv")
print("✅ churn_temiz.csv yüklendi.")
print(f"Boyut: {df.shape}")
print()

# ============================================================
# 2. FEATURE ENGINEERING (Yeni Özellikler Üret)
# ============================================================
print("=" * 50)
print("FEATURE ENGINEERING")
print("=" * 50)

# 1) Ortalama aylık harcama oranı (TotalCharges / tenure)
df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)

# 2) Müşteri kaç hizmet kullanıyor?
hizmetler = ['PhoneService', 'OnlineSecurity', 'OnlineBackup',
             'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
df['TotalServices'] = df[hizmetler].apply(
    lambda row: sum(row == 'Yes'), axis=1
)

# 3) Sözleşme türüne göre sadakat skoru
sozlesme_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
df['ContractScore'] = df['Contract'].map(sozlesme_map)

# 4) Yaşlı ve yalnız mı? (Kırılgan müşteri)
df['SeniorAlone'] = ((df['SeniorCitizen'] == 1) & (df['Partner'] == 'No')).astype(int)

print("✅ 4 yeni özellik eklendi:")
print("   - AvgMonthlySpend  : Ortalama aylık harcama")
print("   - TotalServices    : Kullanılan toplam hizmet sayısı")
print("   - ContractScore    : Sözleşme sadakat skoru")
print("   - SeniorAlone      : Yaşlı ve yalnız müşteri")
print()

# ============================================================
# 3. ENCODING (Kategorik → Sayısal)
# ============================================================
print("=" * 50)
print("ENCODING")
print("=" * 50)

# Hedef değişkeni encode et
df['Churn'] = (df['Churn'] == 'Yes').astype(int)

# Binary kolonları encode et (Yes/No → 1/0)
binary_kolonlar = ['gender', 'Partner', 'Dependents', 'PhoneService',
                   'PaperlessBilling', 'OnlineSecurity', 'OnlineBackup',
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

le = LabelEncoder()
for kolon in binary_kolonlar:
    df[kolon] = le.fit_transform(df[kolon])

# Çok kategorili kolonları One-Hot Encode et
df = pd.get_dummies(df, columns=['MultipleLines', 'InternetService', 'PaymentMethod'], drop_first=True)

# Contract sütununu artık drop et (ContractScore olarak zaten aldık)
df.drop(columns=['Contract'], inplace=True)

print("✅ Tüm kategorik sütunlar sayısala dönüştürüldü.")
print(f"Yeni boyut: {df.shape}")
print()

# ============================================================
# 4. FEATURE / TARGET AYIR
# ============================================================
X = df.drop(columns=['Churn'])
y = df['Churn']

# Sonsuz değerleri NaN yap; NaN'ler adım 3'te sadece eğitim verisinden öğrenilen medyanla doldurulur
X = X.replace([np.inf, -np.inf], np.nan)
print(f"Eksik değer sayısı (adım 3'te doldurulacak): {X.isnull().sum().sum()}")
print()

print(f"X (özellikler) boyutu : {X.shape}")
print(f"y (hedef) boyutu      : {y.shape}")
print(f"Churn=0: {sum(y==0)}, Churn=1: {sum(y==1)}  (dengesiz veri, SMOTE adım 3'te)")
print()

# ============================================================
# 5. HAZIR VERİYİ KAYDET (ölçeklenmemiş, SMOTE uygulanmamış)
# ============================================================
X.to_csv('X_hazir.csv', index=False)
y.to_csv('y_hazir.csv', index=False)

print("=" * 50)
print("✅ X_hazir.csv ve y_hazir.csv kaydedildi.")
print("Bir sonraki adım: 5 Model Eğitimi!")
print("=" * 50)
