"""
Makine Öğrenmesi Ara Ödev - Müşteri Ayrılma (Churn) Tahmini
Türkiye Yapay Zeka Akademisi

AMAÇ
    Temel makine öğrenmesi akışını küçük bir sınıflandırma problemi üzerinde
    uygulamak: veri oluşturma/okuma, inceleme, eksik değer, encoding, ölçekleme,
    öznitelik üretme, train/validation/test bölme, model eğitimi ve değerlendirme.

KÜTÜPHANELER
    numpy, pandas, scikit-learn

ÇALIŞTIRMA ADIMLARI
    1) pip install -r requirements.txt
    2) python churn_tahmini.py
    (musteri_verisi.csv yoksa kod 600 satırlık sentetik veriyi kendisi oluşturur
     ve kaydeder; varsa dosyadan okur.)
"""

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
CSV_YOLU = "musteri_verisi.csv"


# ----------------------------------------------------------------------------
# 2) VERİ SETİNİ HAZIRLAMA
# ----------------------------------------------------------------------------
def veri_olustur(n=600, seed=RANDOM_STATE):
    """Basit, mantıklı ilişkiler içeren sentetik müşteri verisi üretir."""
    rng = np.random.default_rng(seed)

    yas = rng.integers(18, 70, n)
    gelir = rng.normal(25000, 9000, n).clip(8000, 80000).round(0)
    abonelik_suresi = rng.integers(1, 61, n)  # ay
    destek_talebi_sayisi = rng.poisson(2, n)
    sehir = rng.choice(["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"], n,
                       p=[0.35, 0.2, 0.2, 0.15, 0.1])
    uyelik_tipi = rng.choice(["Basic", "Standard", "Premium"], n,
                             p=[0.45, 0.35, 0.2])

    # Churn olasılığı: çok destek talebi, kısa abonelik, Basic üyelik -> risk artar
    skor = (
        -1.0
        + 0.45 * destek_talebi_sayisi
        - 0.05 * abonelik_suresi
        - 0.00004 * (gelir - 25000)
        + np.where(uyelik_tipi == "Basic", 0.8, 0.0)
        + np.where(uyelik_tipi == "Premium", -0.6, 0.0)
        - 0.01 * (yas - 40)
    )
    olasilik = 1 / (1 + np.exp(-skor))
    churn = (rng.random(n) < olasilik).astype(int)

    df = pd.DataFrame({
        "yas": yas,
        "gelir": gelir,
        "abonelik_suresi": abonelik_suresi,
        "destek_talebi_sayisi": destek_talebi_sayisi,
        "sehir": sehir,
        "uyelik_tipi": uyelik_tipi,
        "churn": churn,
    })

    # Gerçekçilik için bilerek bazı eksik değerler ekliyoruz (adım 4'te ele alınacak)
    for kolon, oran in [("gelir", 0.05), ("yas", 0.03), ("sehir", 0.02)]:
        idx = rng.choice(n, int(n * oran), replace=False)
        df.loc[idx, kolon] = np.nan
    return df


if os.path.exists(CSV_YOLU):
    df = pd.read_csv(CSV_YOLU)
    print(f"Veri '{CSV_YOLU}' dosyasından okundu.")
else:
    df = veri_olustur()
    df.to_csv(CSV_YOLU, index=False)
    print(f"Sentetik veri oluşturuldu ve '{CSV_YOLU}' olarak kaydedildi.")

# ----------------------------------------------------------------------------
# 3) VERİ İNCELEME
# ----------------------------------------------------------------------------
print("\n=== İlk 5 satır ===")
print(df.head())
print(f"\nSatır sayısı: {df.shape[0]}, Sütun sayısı: {df.shape[1]}")
print("\n=== Hedef değişken dağılımı (churn) ===")
print(df["churn"].value_counts())
print((df["churn"].value_counts(normalize=True) * 100).round(1).astype(str) + " %")

# ----------------------------------------------------------------------------
# 4) EKSİK DEĞER KONTROLÜ
# ----------------------------------------------------------------------------
print("\n=== Eksik değer sayıları ===")
print(df.isnull().sum())
# Doldurma işlemi (median / en sık değer) aşağıda Pipeline içinde yapılır.
# Nedeni: doldurma istatistikleri sadece TRAIN verisinden öğrenilmeli;
# aksi halde validation/test bilgisi eğitime sızar (data leakage).

# ----------------------------------------------------------------------------
# 7) ÖZNİTELİK ÜRETME (kural tabanlı, istatistik öğrenmediği için bölmeden önce güvenli)
# ----------------------------------------------------------------------------
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)
# Sabit eşiklerle gelir grubu (NaN değerler NaN kalır, pipeline'da doldurulur)
df["gelir_grubu"] = pd.cut(
    df["gelir"],
    bins=[0, 18000, 30000, np.inf],
    labels=["dusuk", "orta", "yuksek"],
).astype(object)
print("\nÜretilen öznitelikler: destek_talebi_var_mi, abonelik_yili, gelir_grubu")

# ----------------------------------------------------------------------------
# 8) TRAIN / VALIDATION / TEST BÖLME (%60 / %20 / %20, stratify)
# ----------------------------------------------------------------------------
X = df.drop(columns=["churn"])
y = df["churn"]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, stratify=y_train_val,
    random_state=RANDOM_STATE,  # 0.25 * 0.80 = %20
)
print(f"\nTrain: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# ----------------------------------------------------------------------------
# 4-5-6) EKSİK DEĞER + ENCODING + ÖLÇEKLEME (ColumnTransformer)
# ----------------------------------------------------------------------------
sayisal = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "abonelik_yili"]
kategorik = ["sehir", "uyelik_tipi", "gelir_grubu"]
ikili = ["destek_talebi_var_mi"]  # zaten 0/1, olduğu gibi bırakılır


def yeni_onisleme():
    return ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler()),
        ]), sayisal),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), kategorik),
        ("ikili", "passthrough", ikili),
    ])


# ----------------------------------------------------------------------------
# 9) MODELLERİ EĞİTME
# ----------------------------------------------------------------------------
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree (bonus)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}

egitilmis = {}
val_sonuclari = []
for ad, model in modeller.items():
    pipe = Pipeline([("onisleme", yeni_onisleme()), ("model", model)])
    pipe.fit(X_train, y_train)
    tahmin = pipe.predict(X_val)
    egitilmis[ad] = pipe
    val_sonuclari.append({
        "Model": ad,
        "Accuracy": accuracy_score(y_val, tahmin),
        "Precision": precision_score(y_val, tahmin, zero_division=0),
        "Recall": recall_score(y_val, tahmin, zero_division=0),
        "F1": f1_score(y_val, tahmin, zero_division=0),
    })

# ----------------------------------------------------------------------------
# 10) VALIDATION KARŞILAŞTIRMASI VE MODEL SEÇİMİ
# ----------------------------------------------------------------------------
val_df = pd.DataFrame(val_sonuclari).set_index("Model").round(3)
print("\n=== Validation performans karşılaştırması ===")
print(val_df)

# Churn'de kaçırılan ayrılan müşteri maliyetlidir; dengeli bir ölçü olarak F1 kullanıldı.
en_iyi_ad = val_df["F1"].idxmax()
print(f"\nValidation F1'e göre seçilen model: {en_iyi_ad}")

# ----------------------------------------------------------------------------
# 11) SEÇİLEN MODELİN TEST DEĞERLENDİRMESİ
# ----------------------------------------------------------------------------
en_iyi = egitilmis[en_iyi_ad]
test_tahmin = en_iyi.predict(X_test)

acc = accuracy_score(y_test, test_tahmin)
prec = precision_score(y_test, test_tahmin, zero_division=0)
rec = recall_score(y_test, test_tahmin, zero_division=0)
f1 = f1_score(y_test, test_tahmin, zero_division=0)
cm = confusion_matrix(y_test, test_tahmin)

print(f"\n=== Test sonuçları ({en_iyi_ad}) ===")
print("Confusion Matrix (satır: gerçek, sütun: tahmin):")
print(pd.DataFrame(cm, index=["Gerçek 0 (kalır)", "Gerçek 1 (ayrılır)"],
                   columns=["Tahmin 0", "Tahmin 1"]))
print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F1-score : {f1:.3f}")

# ----------------------------------------------------------------------------
# 12) KISA YORUM
# ----------------------------------------------------------------------------
print("\n=== Yorum ===")
print(f"Validation F1 skoruna göre en iyi model '{en_iyi_ad}' oldu "
      f"(F1={val_df.loc[en_iyi_ad, 'F1']:.3f}).")
print(f"Test setinde bu model {acc:.1%} accuracy, {rec:.1%} recall ve {f1:.3f} F1 elde etti.")
if en_iyi_ad == "Logistic Regression":
    print("Muhtemel neden: churn ile öznitelikler (destek talebi, abonelik süresi, "
          "üyelik tipi) arasındaki ilişki büyük ölçüde doğrusala yakın olduğu için "
          "basit ve düzenli bir model küçük veride daha iyi genelleme yapar.")
elif en_iyi_ad.startswith("KNN"):
    print("Muhtemel neden: benzer müşteriler benzer davranıyor olabilir; ölçekleme "
          "sayesinde mesafe tabanlı KNN iyi çalışmıştır.")
else:
    print("Muhtemel neden: öznitelikler arasındaki eşik tabanlı kurallar karar ağacı "
          "tarafından iyi yakalanmıştır.")
print(f"Not: Test seti küçük (n={len(y_test)}), bu yüzden sonuçlar farklı rastgele "
      "bölmelerde biraz değişebilir.")
