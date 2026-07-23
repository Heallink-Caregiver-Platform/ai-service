"""
Wrapper untuk model NER medis publik: mfaruqi/indonesian-medical-ner
https://huggingface.co/mfaruqi/indonesian-medical-ner

Model ini SUDAH di-fine-tune oleh pembuatnya (bukan oleh kami) untuk
mengenali 5 entitas dari teks keluhan pasien berbahasa Indonesia:
GEJALA, PENYAKIT, OBAT, TINDAKAN, LOKASI.

Karena sudah siap pakai, kita TIDAK perlu dataset/training sendiri untuk
bagian ini -- tinggal load lewat transformers pipeline dan pakai langsung.

Catatan offline-first: saat PERTAMA KALI dijalankan, transformers akan
mengunduh & meng-cache model ini ke ~/.cache/huggingface (butuh internet
sekali saja). Setelah itu, inferensi berjalan sepenuhnya lokal tanpa
internet -- konsisten dengan prinsip offline-first HealLink.
"""

import logging

from transformers import pipeline

from config import CLINICAL_NER_MODEL_NAME

logger = logging.getLogger(__name__)

CLINICAL_LABELS = ["GEJALA", "PENYAKIT", "OBAT", "TINDAKAN", "LOKASI"]

_pipe = None


def load_clinical_ner_model() -> None:
    """Dipanggil sekali saat startup FastAPI (lihat main.py)."""
    global _pipe
    try:
        _pipe = pipeline(
            "token-classification",
            model=CLINICAL_NER_MODEL_NAME,
            aggregation_strategy="simple",
        )
        logger.info("[clinical_ner] Model %s berhasil dimuat.", CLINICAL_NER_MODEL_NAME)
    except Exception as e:
        _pipe = None
        logger.warning(
            "[clinical_ner] Gagal memuat model %s (%s). Pastikan koneksi "
            "internet tersedia saat pertama kali dijalankan supaya model "
            "bisa diunduh & di-cache. Sampai berhasil dimuat, ekstraksi "
            "entitas klinis akan mengembalikan hasil kosong.",
            CLINICAL_NER_MODEL_NAME, e,
        )


def extract_clinical_entities(text: str) -> dict:
    """
    Return dict label -> list kata/frasa, contoh:
    {
      "GEJALA": ["nyeri", "mual"],
      "PENYAKIT": ["hipertensi"],
      "OBAT": [],
      "TINDAKAN": [],
      "LOKASI": []
    }
    """
    result = {label: [] for label in CLINICAL_LABELS}

    if _pipe is None or not text or not text.strip():
        return result

    try:
        entities = _pipe(text)
    except Exception as e:
        logger.warning("[clinical_ner] Inferensi gagal: %s", e)
        return result

    for ent in entities:
        label = ent.get("entity_group", "")
        word = ent.get("word", "").strip()
        if label in result and word:
            result[label].append(word)

    return result
