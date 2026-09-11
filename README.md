# ExamEcho

AI destekli, **backend odaklı sınav üretim motoru**.  
ExamEcho; kapsam metni, ders notları ve sınav formatı girdilerinden, yapılandırılmış sınav planı (blueprint) ve soru akışı üretmek için tasarlandı.

> Durum: **Public Beta**  
> Konumlandırma: Üretime yakın bir backend engine çekirdeği (tam ürün değil).

## Value Proposition

ExamEcho'nun temel farkı; sadece soru üretmek değil, **üretimin güvenilirliğini yönetmek**.

- Gevşek LLM çıktısını strict domain kurallarına indirger
- Hatalı/eksik çıktılarda fallback + retry ile akışı ayakta tutar
- SSE metadata ile sistem kalitesini gözlemlenebilir hale getirir

## Hedef Kullanıcılar

- LMS ve eğitim platformu ekipleri
- Kurumsal öğrenme/assessment pipeline kuran ekipler
- Soru bankası otomasyonu geliştiren ürün ekipleri
- AI destekli sınav üretim POC'lerini backend-servise dönüştüren geliştiriciler

## Use Cases

- Eğitim platformları için otomatik sınav üretimi
- LMS sistemlerine entegre assessment pipeline
- Kurumsal eğitimlerde içerik üretim otomasyonu
- İçerik dosyalarından (PDF/DOCX) sınav blueprint + soru akışı üretimi

## Neden ExamEcho?

- **Format odaklı üretim**: `test`, `classic`, `mixed`, `coding`, `fill_in_the_blank`
- **Canlı akış mimarisi**: SSE ile blueprint ve soru üretim adımlarını anlık izleme
- **Dayanıklı pipeline**: başarısız LLM çıktılarında doğrulama/normalizasyon ve deterministik fallback
- **Belge tabanlı bağlam**: PDF/DOCX/metin dosyalarından içerik çıkarımı ve vektör indeksleme
- **Gözlemlenebilirlik**: kısmi çıktı, kapsama boşlukları, difficulty hizalama gibi metadata sinyalleri

## Öne Çıkan Yetenekler

- Blueprint üretimi + otomatik tamir denemeleri
- Deterministik blueprint fallback (LLM çıktısı geçersiz olduğunda)
- Question-level yapısal tarama (`correct_answer`, `choices`, `question_type` uyumu)
- Topic/difficulty kapsama takibi
- LLM rate-limit (429) durumlarında retry/backoff davranışı
- Dokümanlardan metin çıkarımı ve chunk bazlı indeksleme

## Mimari

### Pipeline Diyagramı

```mermaid
flowchart LR
    A[Client] --> B[FastAPI API Layer]
    B --> C[Blueprint Generator]
    C --> D[LLM Orchestrator]
    D --> E[LLM Provider]
    C --> F[Domain Mapper]
    F --> G[Exam Blueprint]

    B --> H[Question Generator]
    H --> D
    H --> I[Question Validator]
    H --> J[Quality Filters]
    J --> K[SSE Stream]

    B --> L[Document Extract]
    L --> M[Document Processor]
    M --> N[Vector Store]
```

### SSE Akış Sırası

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant B as BlueprintGenerator
    participant Q as QuestionGenerator

    C->>A: POST /api/v1/exams/generate
    A->>B: generate blueprint
    B-->>A: blueprint
    A-->>C: SSE: blueprint

    A->>Q: generate questions stream
    loop per chunk
        Q-->>A: question | chunk_error | metadata
        A-->>C: SSE event
    end
    A-->>C: SSE: done
```

## Teknoloji Yığını

- Python 3.10+
- FastAPI + Uvicorn
- Pydantic v2
- HTTPX
- ChromaDB
- sentence-transformers
- python-docx, pypdf

## Hızlı Başlangıç (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn src.api.main:app --reload --env-file .env
```

Servis:

- API root: `http://127.0.0.1:8000/`
- Swagger: `http://127.0.0.1:8000/docs`
- OpenAPI: `http://127.0.0.1:8000/openapi.json`

## Docker ile Çalıştırma

```bash
docker compose up --build
```

## API Uç Noktaları

- `GET /`  
  Basit servis sağlık/kimlik cevabı döner.

- `POST /api/v1/documents/extract`  
  Dosyalardan metin çıkarır (`text`, `pdf`, `docx`) ve chunk’ları indeksler.

- `POST /api/v1/exams/generate`  
  SSE akışı ile blueprint + soru üretim sürecini döner.

## Örnek: Sınav Üretimi (SSE)

```bash
curl -N -X POST "http://127.0.0.1:8000/api/v1/exams/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo_user",
    "syllabus_text": "Software engineering fundamentals, requirements analysis, UML, software design principles, testing, version control, agile methods",
    "requested_format": "test",
    "subject": "SOFTWARE"
  }'
```

SSE event tipleri:

- `blueprint`
- `question`
- `chunk_error`
- `generation_metadata`
- `error`
- `done`

## Örnek: Doküman Çıkarımı

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/extract" \
  -F "source_label=DersNotu" \
  -F "user_id=demo_user" \
  -F "files=@./sample_notes.docx"
```

## Metrics ve Benchmark Politikası

ExamEcho her sürümde aynı metrik setini yayınlamayı hedefler:

- `blueprint_validity_rate`
- `fallback_activation_rate`
- `question_generation_success_rate`
- `partial_output_rate`
- `p95_generation_latency_seconds`
- `coverage_alignment_rate`

### Beta Snapshot (v0.1.0-beta)

Bu sürümde production benchmark suite henüz finalize değildir.  
Yine de gözlemlenen degrade senaryo transparan biçimde paylaşılır:

| Metric | Observed (degrade run) | Not |
|---|---:|---|
| expected_question_count | 25 | `generation_metadata.expected_question_count` |
| generated_question_count | 0 | yoğun 429 + yapısal red koşulu |
| blueprint_fallback | yes | deterministik fallback aktif |
| chunk_error_events | >0 | rate-limit altında artar |

Bu tablo **SLA değildir**; yalnızca beta gerçekliğini şeffaf göstermeyi amaçlar.

## Konfigürasyon (Önemli Env Değişkenleri)

- `GROQ_API_KEY`
- `GROQ_MODEL_NAME`
- `GROQ_TIMEOUT_SECONDS`
- `BLUEPRINT_LLM_MAX_RETRIES`
- `QUESTION_LLM_MAX_RETRIES`
- `LLM_ORCHESTRATOR_CALL_TIMEOUT_SECONDS`
- `QUESTION_GENERATION_DEADLINE_SECONDS`
- `QUESTION_GENERATION_CALL_TIMEOUT_SECONDS`
- `QUESTION_VALIDATION_TIMEOUT_SECONDS`
- `QUESTION_VALIDATION_CONCURRENCY`
- `EXAM_GENERATION_TIMEOUT_SECONDS`
- `EXAM_ALLOW_PARTIAL_OUTPUT`
- `CHROMA_PERSIST_PATH`
- `FEEDBACK_DB_PATH`
- `HF_TOKEN` (önerilir; rate-limit ve indirme performansı için)

## Bilinen Sınırlamalar (Beta)

- LLM sağlayıcı TPM sınırlarında (`429`) üretim yavaşlayabilir veya kısmi kalabilir.
- `test` formatında model çıktısı şemaya uymadığında yapısal red oranı artabilir.
- Fallback mekanizmaları sistemi ayakta tutar; ancak her zaman tam soru sayısı garanti edilmez.

## Non-Goals

Bu repository'nin bu aşamadaki hedefi şunlar **değildir**:

- Frontend UI geliştirme
- User authentication/authorization katmanı
- Production deployment orchestration (HA, autoscaling, multi-region)
- Kurumsal SLA ve tam uyumluluk sertifikasyonu

## Yol Haritası

Planlanan geliştirmeler için [ROADMAP.md](./ROADMAP.md) dosyasına bakın.

## Katkı

Katkı süreci için [CONTRIBUTING.md](./CONTRIBUTING.md) dosyasını inceleyin.

## Güvenlik

Güvenlik bildirimi için [SECURITY.md](./SECURITY.md) dosyasını inceleyin.

## Lisans

[MIT](./LICENSE)
