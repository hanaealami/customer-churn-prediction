# ============================================================
# PROJE: Müşteri Kayıp (Churn) Tahmini
# ADIM 1: Veri Yükleme ve Keşifsel Analiz (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Görsel ayarları
plt.rcParams['figure.figsize'] = (10, 6)
sns.set_theme(style="whitegrid")

# ============================================================
# 1. VERİYİ YÜKLE
# ============================================================
# Kaggle'dan indirdiğin zip dosyasını direkt oku (açmana gerek yok!)
import zipfile, os

zip_adi = "yapayzekaodevi.zip"  # ← indirdiğin zip dosyasının adı buysa değiştirme

# Zip içindeki CSV dosyasını bul ve oku
with zipfile.ZipFile(zip_adi, 'r') as z:
    csv_dosyasi = [f for f in z.namelist() if f.endswith('.csv')][0]
    print(f"Zip içinde bulunan CSV: {csv_dosyasi}")
    with z.open(csv_dosyasi) as f:
        df = pd.read_csv(f)

print("=" * 50)
print("VERİ SETİ GENEL BİLGİ")
print("=" * 50)
print(f"Satır sayısı : {df.shape[0]}")
print(f"Sütun sayısı : {df.shape[1]}")
print()

# ============================================================
# 2. İLK BAKIŞ
# ============================================================
print("İlk 5 satır:")
print(df.head())
print()

print("Sütun türleri:")
print(df.dtypes)
print()

print("Temel istatistikler:")
print(df.describe())
print()

# ============================================================
# 3. EKSİK DEĞER ANALİZİ
# ============================================================
print("=" * 50)
print("EKSİK DEĞER ANALİZİ")
print("=" * 50)

# TotalCharges sütunu bazen string olarak gelir, düzelt
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

eksik = df.isnull().sum()
eksik = eksik[eksik > 0]
if len(eksik) > 0:
    print(eksik)
    # Eksik değerleri medyan ile doldur
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    print("→ TotalCharges eksik değerleri medyan ile dolduruldu.")
else:
    print("Eksik değer yok!")
print()

# ============================================================
# 4. HEDEF DEĞİŞKEN ANALİZİ (Churn Dağılımı)
# ============================================================
print("=" * 50)
print("HEDEF DEĞİŞKEN: CHURN DAĞILIMI")
print("=" * 50)
print(df['Churn'].value_counts())
print()

churn_oran = df['Churn'].value_counts(normalize=True) * 100
print(f"Churn = Yes: %{churn_oran['Yes']:.1f}")
print(f"Churn = No : %{churn_oran['No']:.1f}")
print("→ Dengesiz veri! SMOTE ile ele alacağız.")

# Grafik: Churn dağılımı
plt.figure(figsize=(6, 4))
df['Churn'].value_counts().plot(kind='bar', color=['steelblue', 'salmon'], edgecolor='black')
plt.title('Churn Dağılımı')
plt.xlabel('Churn')
plt.ylabel('Müşteri Sayısı')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('grafik_1_churn_dagilimi.png', dpi=150)
plt.show()
print("→ grafik_1_churn_dagilimi.png kaydedildi.")
print()

# ============================================================
# 5. NÜMERİK DEĞİŞKEN ANALİZİ
# ============================================================
print("=" * 50)
print("NÜMERİK DEĞİŞKENLER")
print("=" * 50)

numerik_kolonlar = ['tenure', 'MonthlyCharges', 'TotalCharges']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, kolon in enumerate(numerik_kolonlar):
    sns.histplot(data=df, x=kolon, hue='Churn', kde=True, ax=axes[i], palette=['steelblue', 'salmon'])
    axes[i].set_title(f'{kolon} Dağılımı')
plt.tight_layout()
plt.savefig('grafik_2_numerik_dagilimlar.png', dpi=150)
plt.show()
print("→ grafik_2_numerik_dagilimlar.png kaydedildi.")
print()

# ============================================================
# 6. KATEGORİK DEĞİŞKEN ANALİZİ
# ============================================================
print("=" * 50)
print("KATEGORİK DEĞİŞKENLER")
print("=" * 50)

kategorik_kolonlar = ['gender', 'SeniorCitizen', 'Partner', 'Dependents',
                       'PhoneService', 'InternetService', 'Contract',
                       'PaymentMethod']

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()
for i, kolon in enumerate(kategorik_kolonlar):
    ct = pd.crosstab(df[kolon], df['Churn'], normalize='index') * 100
    ct.plot(kind='bar', ax=axes[i], color=['steelblue', 'salmon'], edgecolor='black')
    axes[i].set_title(f'{kolon} → Churn %')
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=30)
    axes[i].legend(['No', 'Yes'], fontsize=8)
plt.tight_layout()
plt.savefig('grafik_3_kategorik_analiz.png', dpi=150)
plt.show()
print("→ grafik_3_kategorik_analiz.png kaydedildi.")
print()

# ============================================================
# 7. KORELASYON ANALİZİ
# ============================================================
print("=" * 50)
print("KORELASYON MATRİSİ")
print("=" * 50)

# Churn'ü sayısal yap
df['Churn_binary'] = (df['Churn'] == 'Yes').astype(int)

korelasyon = df[numerik_kolonlar + ['Churn_binary']].corr()
print(korelasyon)

plt.figure(figsize=(7, 5))
sns.heatmap(korelasyon, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Korelasyon Matrisi')
plt.tight_layout()
plt.savefig('grafik_4_korelasyon.png', dpi=150)
plt.show()
print("→ grafik_4_korelasyon.png kaydedildi.")
print()

# ============================================================
# 8. TEMİZLENMİŞ VERİYİ KAYDET
# ============================================================
df.drop(columns=['customerID', 'Churn_binary'], inplace=True)
df.to_csv('churn_temiz.csv', index=False)
print("=" * 50)
print("TEMİZLENMİŞ VERİ 'churn_temiz.csv' OLARAK KAYDEDİLDİ.")
print("Bir sonraki adım: Özellik Mühendisliği & SMOTE")
print("=" * 50)
