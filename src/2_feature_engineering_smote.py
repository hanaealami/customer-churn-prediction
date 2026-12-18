# ============================================================
# PROJE: Müşteri Kayıp (Churn) Tahmini
# ADIM 2: Feature Engineering & SMOTE
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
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

# Kalan NaN değerleri temizle
X = X.fillna(X.median())
print(f"✅ Kalan NaN değerleri temizlendi. Toplam NaN: {X.isnull().sum().sum()}")
print()

print(f"X (özellikler) boyutu : {X.shape}")
print(f"y (hedef) boyutu      : {y.shape}")
print()

# ============================================================
# 5. SCALING (Ölçeklendirme)
# ============================================================
print("=" * 50)
print("SCALING")
print("=" * 50)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Scaling sonrası kalan NaN/Inf değerleri temizle
X_scaled = X_scaled.fillna(0)
X_scaled = X_scaled.replace([np.inf, -np.inf], 0)

print("✅ StandardScaler uygulandı.")
print(f"   Kalan NaN sayısı: {X_scaled.isnull().sum().sum()}")
print()

# ============================================================
# 6. SMOTE (Dengesiz Veriyi Dengele)
# ============================================================
print("=" * 50)
print("SMOTE")
print("=" * 50)

print(f"SMOTE öncesi - Churn=0: {sum(y==0)}, Churn=1: {sum(y==1)}")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print(f"SMOTE sonrası - Churn=0: {sum(y_resampled==0)}, Churn=1: {sum(y_resampled==1)}")
print("✅ Veri dengelendi!")
print()

# SMOTE sonrası dağılım grafiği
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['No (0)', 'Yes (1)'], [sum(y==0), sum(y==1)], color=['steelblue', 'salmon'], edgecolor='black')
axes[0].set_title('SMOTE Öncesi')
axes[0].set_ylabel('Müşteri Sayısı')

axes[1].bar(['No (0)', 'Yes (1)'], [sum(y_resampled==0), sum(y_resampled==1)], color=['steelblue', 'salmon'], edgecolor='black')
axes[1].set_title('SMOTE Sonrası')
axes[1].set_ylabel('Müşteri Sayısı')

plt.suptitle('SMOTE: Veri Dengeleme', fontsize=14)
plt.tight_layout()
plt.savefig('grafik_5_smote.png', dpi=150)
plt.show()
print("→ grafik_5_smote.png kaydedildi.")
print()

# ============================================================
# 7. HAZIR VERİYİ KAYDET
# ============================================================
X_resampled.to_csv('X_hazir.csv', index=False)
y_resampled.to_csv('y_hazir.csv', index=False)

print("=" * 50)
print("✅ X_hazir.csv ve y_hazir.csv kaydedildi.")
print("Bir sonraki adım: 5 Model Eğitimi!")
print("=" * 50)