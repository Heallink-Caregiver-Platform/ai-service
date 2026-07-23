"""
Caregiver-Aware Triage.

Sistem ini menggabungkan OUTPUT dari dua "otak" yang berjalan terpisah --
bukan menggabungkan dataset training-nya:

  1. Otak Klinis  : model publik mfaruqi/indonesian-medical-ner
                    (inference/clinical_ner.py) -- ekstrak GEJALA/PENYAKIT
                    dari catatan perawat, murni informatif, TIDAK ikut
                    memengaruhi skor kerentanan sosial di bawah.
  2. Otak Sosial   : IndoBERT hasil fine-tuning kami sendiri (ONNX) di atas
                    dataset sintetis -- menghasilkan skor & badge
                    kerentanan sosial (rentan lupa instruksi, datang tanpa
                    pendamping, perlu komunikasi perlahan).

Kedua hasil ini disatukan di response JSON akhir lewat clinical_entities
+ badges/scores. Jika model sosial (ONNX) belum tersedia -> fallback ke
rule_based_triage() (Tier 1), tapi clinical_entities tetap diisi kalau
model klinis publik berhasil dimuat.
"""

import os
import numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort

from config import (
    TRIAGE_MODEL_DIR,
    TRIAGE_LABELS,
    TRIAGE_LABEL_DISPLAY,
    TRIAGE_THRESHOLD,
)
from schemas import TriageRequest, TriageResponse
from inference.fallback import rule_based_triage
from inference.clinical_ner import extract_clinical_entities
from inference.regex_augment import merge_entities

_session = None
_tokenizer = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def load_triage_model() -> None:
    """Dipanggil sekali saat startup FastAPI (lihat main.py)."""
    global _session, _tokenizer
    onnx_path = os.path.join(TRIAGE_MODEL_DIR, "model.onnx")
    if not os.path.exists(onnx_path):
        print(f"[triage] Model kerentanan sosial (ONNX) belum ditemukan di {onnx_path}. "
              f"Service akan pakai rule-based fallback sampai model dilatih & diekspor.")
        _session = None
        return
    _session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    _tokenizer = AutoTokenizer.from_pretrained(TRIAGE_MODEL_DIR)
    print("[triage] Model kerentanan sosial (IndoBERT ONNX) berhasil dimuat.")


def _structured_adjustment(req: TriageRequest, text_scores: dict) -> dict:
    """Gabungkan skor dari teks dengan sinyal data terstruktur pasien."""
    adjusted = dict(text_scores)

    # 1. Pendamping
    if req.came_alone:
        adjusted["datang_tanpa_pendamping"] = max(adjusted.get("datang_tanpa_pendamping", 0.0), 0.9)
    else:
        # AI dicekik maksimal 0.2 kalau pasien diantar
        adjusted["datang_tanpa_pendamping"] = min(adjusted.get("datang_tanpa_pendamping", 0.0), 0.2)

    # 2. Lupa Instruksi
    if req.late_control_history:
        adjusted["rentan_lupa_instruksi"] = min(1.0, adjusted.get("rentan_lupa_instruksi", 0.0) + 0.2)
    else:
        # CEKIK HALUSINASI AI: maksimal 0.2 kalau riwayat kontrolnya rajin
        adjusted["rentan_lupa_instruksi"] = min(adjusted.get("rentan_lupa_instruksi", 0.0), 0.2)

    # 3. Komunikasi Perlahan
    if req.age >= 65 or req.lives_alone:
        adjusted["perlu_komunikasi_perlahan"] = min(1.0, adjusted.get("perlu_komunikasi_perlahan", 0.0) + 0.2)
    else:
        # CEKIK HALUSINASI AI: maksimal 0.2 kalau usianya belum lansia & tidak tinggal sendiri
        adjusted["perlu_komunikasi_perlahan"] = min(adjusted.get("perlu_komunikasi_perlahan", 0.0), 0.2)

    return adjusted


def _build_reasoning(scores: dict) -> str:
    parts = []
    if scores.get("datang_tanpa_pendamping", 0) >= TRIAGE_THRESHOLD:
        parts.append("pasien datang tanpa pendamping")
    if scores.get("rentan_lupa_instruksi", 0) >= TRIAGE_THRESHOLD:
        parts.append("terdapat indikasi mudah lupa instruksi dari catatan perawat dan/atau riwayat kontrol")
    if scores.get("perlu_komunikasi_perlahan", 0) >= TRIAGE_THRESHOLD:
        parts.append("usia dan/atau kondisi sosial pasien memerlukan pendekatan komunikasi lebih perlahan")
    return "; ".join(parts) if parts else "Tidak ada indikator kerentanan signifikan yang terdeteksi."


def run_triage(req: TriageRequest) -> TriageResponse:
    # 1. Otak klinis: model publik + augmentasi regex (model publik dilatih
    #    di teks keluhan panjang gaya forum, jadi recall-nya kurang di
    #    catatan anamnesis pendek -- regex menutupi kekurangan ini)
    clinical_entities = extract_clinical_entities(req.nurse_notes)
    clinical_entities = merge_entities(clinical_entities, req.nurse_notes)

    # 2. Otak sosial (model kami sendiri)
    if _session is None:
        result = rule_based_triage(req)
        result.clinical_entities = clinical_entities
        return result

    inputs = _tokenizer(
        req.nurse_notes,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    onnx_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
        "token_type_ids": inputs["token_type_ids"].astype(np.int64),
    }
    outputs = _session.run(None, onnx_inputs)
    logits = outputs[0][0]
    text_scores_arr = _sigmoid(logits)

    text_scores = {label: float(text_scores_arr[i]) for i, label in enumerate(TRIAGE_LABELS)}
    final_scores = _structured_adjustment(req, text_scores)

    badges = [
        TRIAGE_LABEL_DISPLAY[label]
        for label, score in final_scores.items()
        if score >= TRIAGE_THRESHOLD
    ]

    # 3. Satukan output kedua otak di response akhir
    return TriageResponse(
        badges=badges,
        scores={k: round(v, 3) for k, v in final_scores.items()},
        reasoning=_build_reasoning(final_scores),
        source="model",
        clinical_entities=clinical_entities,
    )
