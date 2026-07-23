"""
Rule-based fallback untuk Caregiver-Aware Triage.

Dipakai saat model IndoBERT/ONNX tidak tersedia (server lokal Puskesmas
sedang mati/bermasalah). Sesuai proposal: "jika pasien berusia 70 tahun
atau lebih dan datang sendiri, sistem otomatis memunculkan lencana kuning."
Di sini logikanya sedikit diperluas ke tiga label agar tetap konsisten
dengan output model.
"""

from schemas import TriageRequest, TriageResponse
from config import TRIAGE_LABEL_DISPLAY


def rule_based_triage(req: TriageRequest) -> TriageResponse:
    scores = {}

    # Rentan lupa instruksi
    forget_score = 0.0
    if req.age >= 70:
        forget_score += 0.4
    if req.late_control_history:
        forget_score += 0.4
    if "lupa" in req.nurse_notes.lower():
        forget_score += 0.3
    scores["rentan_lupa_instruksi"] = min(forget_score, 1.0)

    # Datang tanpa pendamping (langsung dari data terstruktur)
    scores["datang_tanpa_pendamping"] = 1.0 if req.came_alone else 0.0

    # Perlu komunikasi perlahan
    comm_score = 0.0
    if req.age >= 75:
        comm_score += 0.5
    if req.lives_alone:
        comm_score += 0.3
    scores["perlu_komunikasi_perlahan"] = min(comm_score, 1.0)

    badges = [
        TRIAGE_LABEL_DISPLAY[label]
        for label, score in scores.items()
        if score >= 0.5
    ]

    reasoning = (
        "Dihitung dengan aturan (rule-based fallback) karena model AI lokal "
        "tidak dapat diakses. Berdasarkan usia, status pendamping, dan "
        "riwayat keterlambatan kontrol."
    )

    return TriageResponse(
        badges=badges,
        scores={k: round(v, 3) for k, v in scores.items()},
        reasoning=reasoning,
        source="rule_fallback",
    )
