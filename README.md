# 🚗 OpenCV ile Şerit Takip Sistemi

Bir yol videosundaki şerit çizgilerini klasik bilgisayarlı görü teknikleriyle tespit eden ve aradaki sürüş alanını video üzerinde yeşil ile işaretleyen Python projesi.

## Nasıl Çalışır?

1. **Perspektif dönüşümü:** Görüntünün alt kısmındaki yol bölgesi kuşbakışı görünüme çevrilir (`warp_perspective`).
2. **Eşikleme:** Görüntü gri tona çevrilir, parlak şerit çizgileri ikili maskeye ayrılır (`threshold`).
3. **Histogram + kayan pencere:** Maskenin alt yarısının histogramından sol ve sağ şeridin başlangıcı bulunur, 9 kayan pencereyle çizgiler yukarı doğru takip edilir (`find_lanes`).
4. **Polinom uydurma:** Her şeride 2. dereceden polinom uydurulur (`fit_poly`).
5. **Çizim:** Şeritler arası alan boyanır, ters perspektifle orijinal kareye bindirilir (`draw_lane`).

```
Kare ─▶ Perspektif dönüşümü ─▶ Eşikleme ─▶ Kayan pencere ─▶ Polinom ─▶ Bindirme ─▶ Çıktı
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

Bir yol videosunu `test_video.mp4` adıyla `main.py` ile aynı klasöre koyun ve çalıştırın:

```bash
python main.py
```

Çıkmak için **ESC** tuşuna basın. Video dosyaları boyutları nedeniyle repoya eklenmemiştir.

## Kullanılan Teknolojiler

Python, OpenCV, NumPy

## Geliştirici

**Baran Alkan**: [@baranbaver1999-pixel](https://github.com/baranbaver1999-pixel)
