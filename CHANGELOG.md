# Changelog

Bu proje [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) formatını takip eder.

Bu proje [Semantic Versioning (SemVer)](https://semver.org/) kullanır.

## [0.1.0-beta] - 2026-04-18

### Added

- Backend-only ürünleşme yönüne uygun FastAPI servis yapısı
- `POST /api/v1/exams/generate` SSE akışı (`blueprint`, `question`, `chunk_error`, `generation_metadata`, `done`)
- `POST /api/v1/documents/extract` ile PDF/DOCX/metin çıkarımı ve chunk bazlı indeksleme
- Blueprint üretiminde deterministik fallback mekanizması
- LLM orchestration katmanında retry/backoff ve timeout bütçe yönetimi
- Rate-limit (`429`) senaryoları için retry-after sinyalini okuyarak adaptif bekleme
- Yapısal kalite korumaları (`correct_answer`, `choices`, `question_type` hizalaması)
- `GET /` kök servis status endpoint’i

### Changed

- Proje kapsamı backend motoruna odaklandı; frontend bağımlılığı kaldırıldı
- Çalışma dışı lokal artefaktlar için ignore politikası güçlendirildi
- Env ile yönetilen retry parametreleri eklendi:
  - `BLUEPRINT_LLM_MAX_RETRIES`
  - `QUESTION_LLM_MAX_RETRIES`

### Breaking Changes

- Frontend ile ilgili önceki akışlar bu sürümde kapsam dışına alınmıştır.
- Yayın odağı backend API contract ve engine davranışıdır.

### Known Issues

- Dış LLM sağlayıcı TPM limitlerinde (`429`) üretim performansı düşebilir
- `test` formatında modelin düşük kaliteli çıktı verdiği durumlarda kısmi çıktı oluşabilir
