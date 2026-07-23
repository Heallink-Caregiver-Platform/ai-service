"""
Voice Medical Summary - ekstraksi entitas medis dari transkrip konsultasi.

Strategi (pakai model publik, TIDAK perlu training/dataset sendiri lagi):
  - Diagnosis/Keluhan & Obat -> diambil dari model publik
    mfaruqi/indonesian-medical-ner (label GEJALA+PENYAKIT & OBAT).
  - Jadwal kontrol & Anjuran -> model publik itu TIDAK mencakup dua
    entitas ini (labelnya cuma GEJALA/PENYAKIT/OBAT/TINDAKAN/LOKASI),
    jadi diambil dengan ekstraksi pola (regex) yang disesuaikan gaya
    bahasa instruksi medis Puskesmas, misalnya:
      "kontrol kembali 2 minggu lagi" -> jadwal
      "kurangi konsumsi garam"        -> anjuran

Semua pola regex dicari dengan finditer() (ambil SEMUA kecocokan dalam
teks, digabung dengan "; "), bukan search() (cuma kecocokan pertama) --
supaya transkrip dengan lebih dari satu jadwal/anjuran tidak ada yang
hilang. Batas akhir tangkapan juga pakai [^.,] (berhenti di titik/koma)
alih-alih jumlah karakter tetap, supaya frasa panjang tidak terpotong.

Catatan: "rutin" & "istirahat" tetap dimasukkan ke INSTRUCTION_PATTERN
sesuai keputusan tim -- risikonya, kata "rutin" kadang ikut tertangkap
dari keterangan cara minum obat ("diminum rutin sesudah makan"), bukan
murni anjuran gaya hidup. Karena sekarang multi-match, ini tidak lagi
menutupi anjuran lain yang sebenarnya (beda dari bug versi sebelumnya),
tapi anjuran hasil ekstraksi tetap perlu diverifikasi nakes sebelum
dikirim ke keluarga (sesuai proposal 4.3.2 poin 3: "diverifikasi dan
disetujui oleh tenaga kesehatan sebelum dikirim").
"""

import re

from schemas import NERRequest, NERResponse
from inference.clinical_ner import extract_clinical_entities
from inference.regex_augment import merge_entities

SCHEDULE_PATTERN = re.compile(
    r"kontrol\s(kembali\s)?[^.,]{0,60}?(minggu|hari|bulan|tanggal)[^.,]{0,30}",
    re.IGNORECASE,
)
INSTRUCTION_PATTERN = re.compile(
    r"(kurangi|hindari|jangan|perbanyak|rutin|istirahat|diminum|pasang|cek)[^.,]{0,40}",
    re.IGNORECASE,
)


def _dedupe(items):
    """Hilangkan duplikat tapi pertahankan urutan kemunculan."""
    return list(dict.fromkeys(items))


def _extract_all(pattern: re.Pattern, text: str) -> list:
    """Ambil SEMUA kecocokan pola dalam teks (bukan cuma yang pertama)."""
    return _dedupe([m.group(0).strip().rstrip(",.") for m in pattern.finditer(text)])


def _extract_schedule(text: str):
    matches = _extract_all(SCHEDULE_PATTERN, text)
    return "; ".join(matches) if matches else None


def _extract_instructions(text: str):
    matches = _extract_all(INSTRUCTION_PATTERN, text)
    return "; ".join(matches) if matches else None


def run_ner(req: NERRequest) -> NERResponse:
    # Model publik + augmentasi regex (GEJALA/PENYAKIT/OBAT/TINDAKAN) --
    # sama seperti di triage.py, supaya entitas yang terlewat model
    # (misal nama obat/istilah yang tidak ada di data training model
    # publik) tetap tertangkap lewat daftar keyword.
    entities = extract_clinical_entities(req.transcript)
    entities = merge_entities(entities, req.transcript)

    # Gabungkan GEJALA dan PENYAKIT agar tidak ada keluhan yang terbuang
    gejala = entities.get("GEJALA", [])
    penyakit = entities.get("PENYAKIT", [])
    temuan_medis = _dedupe(gejala + penyakit)

    diagnosis = ", ".join(temuan_medis) or None
    medication = ", ".join(_dedupe(entities.get("OBAT", []))) or None
    schedule = _extract_schedule(req.transcript)
    instructions = _extract_instructions(req.transcript)

    name = req.patient_name or "Pasien"
    date = req.visit_date or "hari ini"

    summary_parts = [f"{name} diperiksa pada {date}."]
    if diagnosis:
        summary_parts.append(f"Diagnosis/Keluhan: {diagnosis}.")
    if medication:
        summary_parts.append(f"Obat: {medication}.")
    if schedule:
        summary_parts.append(f"Kontrol: {schedule}.")
    if instructions:
        summary_parts.append(f"Anjuran: {instructions}.")

    return NERResponse(
        diagnosis=diagnosis,
        medication=medication,
        control_schedule=schedule,
        instructions=instructions,
        summary_text=" ".join(summary_parts),
    )