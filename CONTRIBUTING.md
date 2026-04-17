# Contributing to ExamEcho

Katkı vermek istediğin için teşekkürler.

## 1) Başlamadan Önce

- Bu repo şu an **beta** aşamasındadır.
- Büyük kırılımlarda önce issue açarak yaklaşımı netleştirin.
- Hedef: güvenilir backend motoru, açık ve doğrulanabilir değişiklikler.

## 2) Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn src.api.main:app --reload --env-file .env
```

## 3) Branch ve Commit Düzeni

- Branch örnekleri:
  - `feat/<short-description>`
  - `fix/<short-description>`
  - `docs/<short-description>`
- Commit mesajları net ve eylem odaklı olmalı.
  - Örnek: `fix(question-generator): improve TEST answer-choice normalization`

## 4) Code Style ve Kalite Standardı

ExamEcho katkılarında aşağıdaki standartlar beklenir:

- Formatter: `black`
- Linter: `ruff`
- Type check: `mypy`
- Test: `pytest`

Önerilen komut seti:

```bash
python -m black src tests
python -m ruff check src tests
python -m mypy src
pytest -q
```

Not: Bu araçlar pipeline ile hizalı olmalıdır; yerelde çalıştırmadan PR açmamanız önerilir.

## 5) CI/CD Politikası

Tüm PR’lar merge öncesi aşağıdaki kontrolleri geçmelidir:

- lint
- type-check
- tests

CI başarısızsa PR merge edilmez.

## 6) Review Standardı

- Minimum: **1 maintainer approval**
- Aşağıdaki alanlara dokunan değişikliklerde önerilen: **2 reviewer**
  - `src/orchestration/*`
  - `src/services/question_generator.py`
  - `src/mappers/*`
  - API contract değişiklikleri

## 7) Pull Request Checklist

- Değişiklik kapsamı ve motivasyonu açıklandı
- İlgili issue bağlantısı eklendi (varsa)
- Kırıcı değişiklikler not edildi
- Yeni env değişkenleri dokümante edildi
- README/CHANGELOG güncellendi (gerekliyse)
- CI çıktısı yeşil

## 8) Scope Notu

Bu repo şu anda backend engine odaklıdır. Frontend kapsam dışıdır.
