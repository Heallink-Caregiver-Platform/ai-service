import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Direktori model hasil training (PyTorch) & hasil ekspor (ONNX)
TRIAGE_MODEL_DIR = os.path.join(MODELS_DIR, "triage-indobert-onnx")
NER_MODEL_DIR = os.path.join(MODELS_DIR, "ner-indobert-onnx")

BASE_MODEL_NAME = "indobenchmark/indobert-base-p1"

# Model NER medis publik (sudah di-fine-tune oleh pembuatnya, tidak perlu
# training/dataset sendiri): https://huggingface.co/mfaruqi/indonesian-medical-ner
# Label yang tersedia: GEJALA, PENYAKIT, OBAT, TINDAKAN, LOKASI
CLINICAL_NER_MODEL_NAME = "mfaruqi/indonesian-medical-ner"

# ---- Caregiver-Aware Triage ("otak sosial" -- ini yang kita latih sendiri) ----
TRIAGE_LABELS = [
    "rentan_lupa_instruksi",
    "datang_tanpa_pendamping",
    "perlu_komunikasi_perlahan",
]

TRIAGE_LABEL_DISPLAY = {
    "rentan_lupa_instruksi": "Rentan Lupa Instruksi",
    "datang_tanpa_pendamping": "Datang Tanpa Pendamping",
    "perlu_komunikasi_perlahan": "Perlu Komunikasi Perlahan",
}

TRIAGE_THRESHOLD = 0.3
