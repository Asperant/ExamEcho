# Security Policy

ExamEcho güvenlik bildirimleri için bu politikayı takip eder.

## Supported Versions

Şu an aktif geliştirme hattı: **0.1.x-beta**

## Security Contact Channels

Tercih edilen kanal (private):

- GitHub `Security` sekmesinden **Private Vulnerability Reporting**

Alternatif kanal:

- Repository owner ile GitHub üzerinden doğrudan private iletişim

Public issue üzerinde exploit detayları paylaşmayın.

## Severity Classification

| Severity | Tanım | Hedef Öncelik |
|---|---|---|
| Critical | Uzaktan kod çalıştırma, auth bypass, yüksek etkili data exposure | Anında triage + hotfix |
| High | Önemli erişim ihlali, yetki artışı, ciddi gizlilik riski | Hızlı düzeltme |
| Medium | Sınırlı etki, çevresel koşula bağlı güvenlik açığı | Planlı düzeltme |
| Low | Düşük etki, bilgi sızıntısı veya sertleştirme açığı | Backlog / planlı iyileştirme |

## Reporting a Vulnerability

Güvenlik açığı tespit ettiyseniz lütfen public issue açmadan önce private bildirim yapın.

- Konu: `SECURITY: <short summary>`
- İçerik:
  - Etkilenen endpoint/katman
  - Yeniden üretim adımları
  - Beklenen/gerçekleşen davranış
  - Etki seviyesi (Critical/High/Medium/Low)
  - Mümkünse PoC

## Response Targets

- İlk yanıt hedefi: 72 saat
- Triaging + doğrulama: 7 gün
- Kritik sorunlar için hızlı hotfix önceliği

## Security Notes (Current Beta)

- `.env` ve benzeri secret dosyaları repoya dahil etmeyin
- API anahtarlarını yalnızca ortam değişkenlerinden sağlayın
- Rate-limit ve maliyet riskleri için LLM çağrı bütçelerini izleyin
- Production kullanımı öncesinde ek güvenlik sertleştirmesi önerilir
