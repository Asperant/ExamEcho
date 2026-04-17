# Roadmap

ExamEcho hedefi, backend çekirdeğini kademeli olarak **beta -> release candidate -> stable** seviyesine taşımaktır.

## Zaman Planı ve Öncelik Çerçevesi

- `P0`: kararlılık ve doğruluk için kritik
- `P1`: ürün kalitesi ve operasyonel olgunluk
- `P2`: platformlaşma ve ölçeklenme

## Q2 2026 — Phase 1: Beta Stabilizasyonu

- `P0` `test` formatında yapısal geçerlilik oranını yükseltme
- `P0` `429` dayanıklılığı için chunk stratejisi ve token bütçesi optimizasyonu
- `P1` `generation_metadata` ve coverage diagnostics çıktılarının genişletilmesi
- `P1` doküman çıkarımında dosya türü edge-case iyileştirmeleri (DOCX/PDF)

## Q3 2026 — Phase 2: Üretim Kalitesi

- `P0` model sağlayıcı katmanında pluggable provider politikaları
- `P0` deterministik fallback kalitesini subject bazlı artırma
- `P1` daha güçlü soru kalite puanlama ve otomatik regenerator döngüsü
- `P1` uçtan uca benchmark suite ve metrik yayın standardı

## Q4 2026 — Phase 3: Platformlaşma

- `P1` multi-tenant kullanıcı ayırımı ve kullanım kotası
- `P1` API key tabanlı erişim kontrolü ve audit log altyapısı
- `P2` izlenebilirlik panosu (latency, quality, partial output oranı)
- `P2` sürümleme + geriye uyumluluk kuralları

## Q1 2027 — Phase 4: Ürünleşme

- `P1` resmi SDK/Client paketleri
- `P1` yönetilen deployment şablonları (Docker/K8s)
- `P2` referans entegrasyonlar (LMS, question bank sistemleri)
- `P2` enterprise güvenlik ve uyumluluk iyileştirmeleri

---

Öneri ve katkılar için issue açabilir veya pull request gönderebilirsiniz.
