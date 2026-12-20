# Müşteri Ayrılma (Churn) Tahmini – Makine Öğrenmesi Ara Ödev

Türkiye Yapay Zeka Akademisi – Makine Öğrenmesi Ara Ödevi

## Projenin Amacı
Temel makine öğrenmesi akışını (veri inceleme, ön işleme, öznitelik üretme,
train/validation/test bölme, model eğitimi ve değerlendirme) müşteri ayrılma
tahmini üzerinde tek bir Python dosyasında uygulamak.
Hedef değişken `churn`: 0 = müşteri kalır, 1 = müşteri ayrılır.

## Dosyalar
- `churn_tahmini.py` – tüm akışı içeren ana kod
- `musteri_verisi.csv` – 600 satırlık sentetik müşteri verisi (kod tarafından üretilir)
- `requirements.txt` – gerekli kütüphaneler

## Nasıl Çalıştırılır
```bash
pip install -r requirements.txt
python churn_tahmini.py
```
CSV dosyası yoksa kod veriyi otomatik oluşturur; varsa dosyadan okur.

## Akış Özeti
1. Veri: yaş, gelir, abonelik süresi, destek talebi sayısı, şehir, üyelik tipi, churn (bilinçli olarak az miktarda eksik değer eklenmiştir)
2. İnceleme: ilk satırlar, boyut, hedef dağılımı (%73 kalır / %27 ayrılır), eksik değerler
3. Eksik değer: sayısallarda medyan, kategoriklerde en sık değer ile doldurma
4. Encoding / ölçekleme: One-Hot Encoding ve StandardScaler
5. Yeni öznitelikler: `destek_talebi_var_mi`, `abonelik_yili`, `gelir_grubu`
6. Bölme: %60 train / %20 validation / %20 test (`stratify` ile)
7. Modeller: Logistic Regression, KNN, Decision Tree (bonus)
8. Seçim: validation F1 skoru; seçilen model test setinde değerlendirilir

Not: Doldurma ve ölçekleme `Pipeline` içinde yalnızca train verisinden öğrenilir,
böylece validation/test verisinden bilgi sızması (data leakage) önlenir.

## Sonuçlar
Validation F1: Logistic Regression 0.407, KNN 0.321, Decision Tree 0.316.
Seçilen model **Logistic Regression**; test sonuçları:

| Metrik | Değer |
|---|---|
| Accuracy | 0.800 |
| Precision | 0.722 |
| Recall | 0.406 |
| F1-score | 0.520 |

Confusion matrix (test): 83 TN, 5 FP, 19 FN, 13 TP.

## Kısa Yorum
Logistic Regression en iyi sonucu verdi. Veride ilişkiler büyük ölçüde doğrusala
yakın olduğu ve veri seti küçük olduğu için basit bir model daha iyi genelleme
yaptı. Accuracy yüksek görünse de recall düşük (%40): ayrılacak müşterilerin
yarıdan fazlası yakalanamıyor, çünkü sınıflar dengesiz. Geliştirme olarak
`class_weight="balanced"`, karar eşiğini düşürme veya daha fazla veri denenebilir.
Test seti küçük (120 satır) olduğundan sonuçlar farklı rastgele bölmelerde değişebilir.
