# HealLink AI Service

Microservice Python (FastAPI) untuk dua fitur AI HealLink: **Caregiver-Aware
Triage** dan **Voice Medical Summary**. Berjalan sebagai layanan terpisah di
server lokal Puskesmas, dipanggil oleh backend Go lewat HTTP — bukan bagian
dari Go maupun Flutter.

```
Flutter (nakes input) -> Go backend -> [service ini] -> Go backend -> Flutter/Family Connect
```

## Arsitektur: dua "otak" yang digabung di output, bukan di data training

| | Otak Klinis | Otak Sosial |
|---|---|---|
| Tugas | Ekstrak GEJALA/PENYAKIT/OBAT dari teks | Deteksi kerentanan sosial (rentan lupa instruksi, datang sendiri, dst) |
| Model | **Publik**, sudah di-fine-tune: [`mfaruqi/indonesian-medical-ner`](https://huggingface.co/mfaruqi/indonesian-medical-ner) | **Buatan sendiri**: IndoBERT di-fine-tune di atas dataset sintetis |
| Perlu training? | **Tidak** — tinggal load & pakai | **Ya** — lihat bagian Training di bawah |
| Dipakai di | `/triage` (info tambahan) & `/ner-summary` (diagnosis+obat) | `/triage` (badge & skor utama) |

Kedua model berjalan independen. Yang disatukan hanyalah **hasil output
JSON**-nya di endpoint `/triage` — bukan data training-nya. Model klinis
sama sekali tidak memengaruhi skor kerentanan sosial; dia cuma menambahkan
konteks (gejala/penyakit apa yang disebut di catatan perawat) untuk
ditampilkan berdampingan di dasbor nakes.

## Kebutuhan RAM/CPU

Kedua model berbasis IndoBERT-base (~110 juta parameter). Model otak sosial
dikuantisasi ke ONNX int8 (~100–150 MB). Model otak klinis (mfaruqi) dimuat
langsung lewat `transformers` — ukurannya serupa. Total footprint keduanya
jalan lancar di CPU dengan RAM 8 GB.

## Struktur folder

```
ai-service/
├── main.py                        # FastAPI app (entry point)
├── config.py                      # path model, nama label, nama model publik
├── schemas.py                     # skema request/response (Pydantic)
├── inference/
│   ├── clinical_ner.py             # otak klinis: wrapper model publik mfaruqi
│   ├── triage.py                   # otak sosial + gabungkan dgn output otak klinis
│   ├── ner.py                      # Voice Medical Summary (pakai otak klinis + regex)
│   └── fallback.py                 # rule-based fallback utk otak sosial
├── training/                       # HANYA untuk otak sosial (triage)
│   ├── train_triage.py             # fine-tune IndoBERT -> multi-label classifier
│   ├── export_onnx.py              # ekspor + kuantisasi ke ONNX
│   ├── data_gen/
│   │   ├── vocab_triage.py          # kosakata generator dataset sintetis
│   │   └── generate_triage_data.py
│   └── data/
│       ├── triage_sample.jsonl     # dataset contoh tulis-tangan (16 baris)
│       └── triage_generated.jsonl  # hasil generator (~500 baris)
├── requirements.txt
└── Dockerfile
```

> Tidak ada lagi folder training untuk NER medis (diagnosis/obat) — itu
> sepenuhnya digantikan oleh model publik `mfaruqi/indonesian-medical-ner`.

## Cara menjalankan

### 1. Install dependency

```bash
cd ai-service
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Model otak klinis (mfaruqi) — tidak perlu setup apa pun

Otomatis terunduh & ter-cache saat pertama kali `uvicorn` dijalankan (butuh
internet sekali saja, lalu bisa jalan offline). Tidak ada langkah training.

### 3. Model otak sosial (triage) — perlu di-fine-tune dulu

Kalau belum dilatih, endpoint `/triage` otomatis pakai rule-based fallback
(tetap bisa didemokan, cuma belum "belajar" dari teks).

```bash
# Opsional: generate dataset sintetis lebih banyak (default sudah ada ~500 baris)
python -m training.data_gen.generate_triage_data --n 500

# Fine-tuning
python -m training.train_triage --data training/data/triage_generated.jsonl

# Ekspor & kuantisasi ke ONNX
python -m training.export_onnx
```

### 4. Jalankan service

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Dokumentasi otomatis: `http://localhost:8000/docs`

## Contoh pemanggilan (untuk tim Go)

**Caregiver-Aware Triage** — response menggabungkan otak klinis + otak sosial

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
  "age": 68,
  "came_alone": true,
  "late_control_history": false,
  "lives_alone": true,
  "nurse_notes": "Pasien ada riwayat stroke ringan dan hipertensi, tapi sekarang hanya datang karena mengeluh kesemutan di jari tangan dan kaki. Tanpa keluhan mual atau muntah. Sudah dilakukan cek gula darah dan diberikan vitamin b complex."
}'
```

Respons:
```json
{
  "badges": [
    "Datang Tanpa Pendamping",
    "Perlu Komunikasi Perlahan"
  ],
  "scores": {
    "rentan_lupa_instruksi": 0.2,
    "datang_tanpa_pendamping": 0.952,
    "perlu_komunikasi_perlahan": 1
  },
  "reasoning": "pasien datang tanpa pendamping; usia dan/atau kondisi sosial pasien memerlukan pendekatan komunikasi lebih perlahan",
  "source": "model",
  "clinical_entities": {
    "GEJALA": [
      "kesemutan"
    ],
    "PENYAKIT": [],
    "OBAT": [
      "vitamin b complex"
    ],
    "TINDAKAN": [
      "cek gula darah"
    ],
    "LOKASI": [
      "jari tangan",
      "kaki"
    ]
  }
}
```

**Voice Medical Summary**

```bash
curl -X POST http://localhost:8000/ner-summary \
  -H "Content-Type: application/json" \
  -d '{
  "transcript": "Bapak Joko dulu ada riwayat asma dan maag, tapi sekarang datang dengan keluhan nyeri hebat di pinggang, belakang, dan lutut. Tidak mengalami mual atau muntah. Tolong pasang infus dan cek lab segera. Obatnya berikan amoxicillin dan paracetamol 500 mg, serta ingatkan pasien untuk perbanyak minum air putih.",
  "patient_name": "Bapak Joko",
  "visit_date": "23 Juli 2026"
}'
```

Respons:
```json
{
  "diagnosis": "nyeri hebat",
  "medication": "paracetamol 500 mg, amoxicillin",
  "control_schedule": null,
  "instructions": "pasang infus dan cek lab segera; perbanyak minum air putih",
  "summary_text": "Bapak Joko diperiksa pada 23 Juli 2026. Diagnosis/Keluhan: nyeri hebat. Obat: paracetamol 500 mg, amoxicillin. Anjuran: pasang infus dan cek lab segera; perbanyak minum air putih."
}
```

> **Catatan Arsitektur (Hybrid AI + Rule-Based):** 
> Ekstraksi `diagnosis` (GEJALA/PENYAKIT), `medication` (OBAT), TINDAKAN, dan LOKASI menggunakan pendekatan **Hybrid**. Hasil dari model publik (IndoBERT) digabungkan dengan **Regex Augmentation** untuk memastikan *recall* tinggi. Sistem dilengkapi filter logika (*Scope Terminator*) untuk mengabaikan riwayat penyakit masa lalu dan keluhan yang dinegasikan (misal: "tidak mual"), sehingga meminimalisir halusinasi AI.

## Integrasi ke Go

Go tinggal `http.Post` ke endpoint ini dan parse JSON balasannya — tidak
perlu import library ML apa pun di sisi Go. Kontrak API lengkap ada di
`http://localhost:8000/openapi.json` (auto-generated oleh FastAPI).

## Soal STT (Vosk) — tidak ada di service ini

Speech-to-Text (Vosk) berjalan **on-device di Flutter**, bukan di
microservice Python ini. Alasannya cocok untuk arsitektur offline-first:
- Vosk model Indonesia (~50MB) jalan penuh offline di HP/tablet nakes.
- Privasi: audio pasien tidak pernah meninggalkan perangkat, cuma teks
  transkrip yang diteruskan ke service ini (endpoint `/ner-summary`).
- Ringan & cepat, cocok untuk perangkat spesifikasi rendah di Puskesmas.

Kalau perlu menambah kosakata medis ke Vosk (nama obat, istilah lokal),
itu dilakukan lewat custom vocabulary/grammar di sisi Flutter, bukan di
sini.

## Menjalankan lewat Docker (opsional)

```bash
docker build -t heallink-ai-service .
docker run -p 8000:8000 heallink-ai-service
```

## Dari mana dataset otak sosial (triage)?

Tidak ada dataset publik untuk "kerentanan sosial lansia" — ini konsep baru
HealLink sendiri, jadi dataset dibangun sintetis lewat generator berbasis
template di `training/data_gen/`. Teks dan label dibangun bersamaan secara
terprogram, jadi otomatis akurat tanpa perlu anotasi manual.

```bash
python -m training.data_gen.generate_triage_data --n 500
```
## Fitur Pemrosesan Klinis (Penting untuk Frontend)

Untuk menjamin keamanan pasien dan kemudahan rendering UI di Flutter, *service* ini sudah dilengkapi:

2. **Ekstraksi LOKASI Anatomi:**
   Sistem memisahkan entitas `LOKASI` (seperti "kaki", "pinggang", "jari tangan") secara independen, siap dipetakan ke komponen visual/chip di layar Flutter.
4. **Smart Deduplication & Scope Terminator:**
   Duplikasi entitas yang tumpang tindih otomatis disatukan (misal: "darah" dan "darah tinggi" -> "darah tinggi"). Sistem juga otomatis membuang keluhan/penyakit yang merupakan riwayat masa lalu (ditandai kata "dulu/riwayat") kecuali dianulir oleh kata "tapi/sekarang".

**Catatan jujur untuk laporan**: dataset sintetis ini berbasis kosakata yang
disusun tim (bukan data pasien riil). Untuk pengembangan lanjutan pasca-hackathon,
kosakata di `training/data_gen/vocab_triage.py` perlu diperkaya dan idealnya
divalidasi dengan sampel data riil (teranonimisasi) dari Puskesmas mitra.