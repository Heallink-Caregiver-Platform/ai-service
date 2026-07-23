"""
Augmentasi berbasis regex/keyword untuk entitas klinis: GEJALA, PENYAKIT,
OBAT, TINDAKAN.

Model publik mfaruqi/indonesian-medical-ner dilatih di teks keluhan pasien
gaya forum (Alodokter) yang cenderung panjang & naratif. Catatan anamnesis
perawat di Caregiver-Aware Triage biasanya jauh lebih pendek dan gaya
bahasanya berbeda (lebih ke istilah baku/singkat ala klinis), jadi recall
model untuk keempat entitas ini sering kurang tepat di teks seperti ini.

Modul ini MENAMBAHKAN (bukan menggantikan) hasil model dengan pencocokan
keyword/regex, lalu digabung (union + dedupe) lewat merge_entities().
Kalau salah satu sumber (model atau regex) meleset, sumber lain masih
bisa menutupi. LOKASI sengaja tidak diaugmentasi karena tidak dilaporkan
bermasalah.

Setelah digabung, entitas yang DINEGASIKAN di teks (mis. "tidak ada
keluhan pusing") disaring keluar lewat _filter_negated() -- berlaku untuk
entitas dari model publik MAUPUN dari regex, karena keduanya sama-sama
cuma cocokkan kata tanpa paham konteks negasi.
"""

import re

# ---- GEJALA (keluhan/simtom yang umum dicatat di anamnesis lansia) ----
GEJALA_KEYWORDS = [
    "nyeri", "pusing", "mual", "muntah", "demam", "batuk", "pilek",
    "sesak napas", "sesak", "lemas", "pegal", "gatal", "diare", "sembelit",
    "sulit tidur", "insomnia", "nafsu makan menurun", "berat badan turun",
    "bengkak", "kesemutan", "mati rasa", "sakit kepala", "sakit perut",
    "sakit pinggang", "gemetar", "berkeringat dingin", "jantung berdebar",
    "penglihatan kabur", "telinga berdenging", "sulit buang air kecil",
    "sering buang air kecil", "sulit bernapas", "lemah", "linglung",
    "bingung", "sulit fokus",
]

# ---- PENYAKIT (diagnosis umum di Puskesmas) ----
PENYAKIT_KEYWORDS = [
    "hipertensi", "diabetes tipe 1", "diabetes tipe 2", "diabetes",
    "stroke ringan", "stroke", "asma", "tbc", "tuberkulosis",
    "kolesterol tinggi", "asam urat tinggi", "asam urat", "maag", "gerd",
    "infeksi saluran kemih", "infeksi saluran pernapasan",
    "demam berdarah", "tipes", "tifoid", "anemia", "osteoporosis",
    "rematik", "katarak", "gagal ginjal", "gagal jantung", "pneumonia",
    "bronkitis", "vertigo", "migrain", "radang tenggorokan",
    "radang paru-paru", "radang usus", "radang ginjal", "radang hati",
    "darah tinggi", "darah rendah", "hipotensi", "hipotermia", "hipotensi ortostatik",
]

# ---- OBAT (nama obat umum di Puskesmas) ----
COMMON_DRUGS = [
    "amlodipin", "metformin", "aspilet", "paracetamol", "amoxicillin",
    "simvastatin", "allopurinol", "omeprazole", "captopril", "furosemide",
    "glibenklamid", "cetirizine", "dexamethasone", "ibuprofen",
    "asam mefenamat", "vitamin b complex", "cefadroxil", "ranitidine",
    "loratadine", "salbutamol", "antasida", "domperidone", "salep",
    "antibiotik", "antihistamin", "antijamur", "antivirus", "kortikosteroid",
]

# ---- TINDAKAN (tindakan medis umum) ----
TINDAKAN_KEYWORDS = [
    "rawat inap", "rawat jalan", "pasang infus", "infus",
    "suntik", "injeksi", "operasi", "jahit luka", "dirujuk", "rujuk",
    "cek lab", "periksa darah", "cek gula darah", "rontgen", "usg",
    "vaksinasi", "nebulizer", "kumbah lambung", "ganti perban",
    "pemeriksaan fisik", "observasi", "kompres",
]

# ---- LOKASI (anatomi tubuh umum) ----
LOKASI_KEYWORDS = [
    "kepala", "mata", "telinga", "hidung", "mulut", "tenggorokan",
    "leher", "bahu", "dada", "perut", "lambung", "ulu hati",
    "pinggang", "punggung", "belakang", "tangan", "lengan",
    "jari", "kaki", "lutut", "betis", "sendi", "tulang",
    "otot", "ginjal", "paru", "paru-paru", "jantung", "hati", "usus"
]

def _build_pattern(keywords: list, with_dosage: bool = False) -> re.Pattern:
    """
    Catatan penting soal imbuhan Bahasa Indonesia: kata dasar sering
    ditempeli akhiran seperti "-nya" tanpa spasi ("demam" -> "demamnya",
    "batuk" -> "batuknya"). \\b di akhir kata TIDAK akan match kalau ada
    akhiran nempel seperti itu, karena tidak ada "batas kata" di antara
    huruf terakhir keyword dan "nya". Makanya di sini "(nya)?" ditambahkan
    sebagai akhiran opsional, bukan dengan menambah entri baru
    "kata+nya" satu-satu ke daftar keyword (tidak scalable & gampang
    kelewatan salah satu variasi).
    """
    body = r"\b(" + "|".join(re.escape(k) for k in keywords) + r")(nya)?\b"
    if with_dosage:
        body += r"(\s\d+\s?(mg|ml|gram))?"
    return re.compile(body, re.IGNORECASE)


GEJALA_PATTERN = _build_pattern(GEJALA_KEYWORDS)
PENYAKIT_PATTERN = _build_pattern(PENYAKIT_KEYWORDS)
OBAT_PATTERN = _build_pattern(COMMON_DRUGS, with_dosage=True)
TINDAKAN_PATTERN = _build_pattern(TINDAKAN_KEYWORDS)
LOKASI_PATTERN = _build_pattern(LOKASI_KEYWORDS)


def _extract(pattern: re.Pattern, text: str) -> list:
    if not text:
        return []
    results = []
    for m in pattern.finditer(text):
        surface = m.group(0).strip()
        # Buang akhiran "-nya" dari hasil tampilan (bukan dari pencocokan)
        # supaya "demamnya" tampil rapi sebagai "demam".
        if surface.lower().endswith("nya"):
            surface = surface[: -len("nya")].strip()
        if surface:
            results.append(surface)
    return results


def extract_gejala_regex(text: str) -> list:
    return _extract(GEJALA_PATTERN, text)


def extract_penyakit_regex(text: str) -> list:
    return _extract(PENYAKIT_PATTERN, text)


def extract_obat_regex(text: str) -> list:
    return _extract(OBAT_PATTERN, text)


def extract_tindakan_regex(text: str) -> list:
    return _extract(TINDAKAN_PATTERN, text)

def extract_lokasi_regex(text: str) -> list:
    return _extract(LOKASI_PATTERN, text)


def _dedupe(items: list) -> list:
    """Hilangkan duplikat persis maupun overlap (substring)."""
    if not items:
        return []
        
    # Urutkan dari string paling panjang agar dievaluasi lebih dulu
    items = sorted(items, key=len, reverse=True)
    result = []
    
    for item in items:
        key = item.lower().strip()
        if not key:
            continue
            
        # Cek apakah string ini adalah bagian dari entitas valid yang sudah disimpan
        is_substring = any(key in saved.lower() for saved in result)
        
        if not is_substring:
            result.append(item)
            
    return result


# Kata/frasa yang menandakan negasi -- kalau muncul di klausa yang sama
# SEBELUM sebuah entitas, entitas itu dianggap "ditiadakan" dan dibuang.
# Contoh: "Tidak ada keluhan pusing atau mual" -> pusing & mual TIDAK
# dianggap gejala, karena justru sedang dinyatakan TIDAK ADA.
NEGATION_CUES = [
    "tidak ada keluhan", "tidak ada riwayat", "tidak ada",
    "tanpa keluhan", "tanpa", "bukan", "belum ada", "belum pernah",
    "tidak mengalami", "tidak", "belum",
]

# Gabungan kata negasi dan riwayat masa lalu
EXCLUSION_CUES = [
    "tidak ada keluhan", "tidak ada riwayat", "tidak ada",
    "tanpa keluhan", "tanpa", "bukan", "belum ada", "belum pernah",
    "tidak mengalami", "tidak", "belum",
    "riwayat", "dulu", "pernah" # <-- Tambahan penangkap masa lalu
]

# Kata yang memutus efek negasi/riwayat pada kalimat yang sama
SCOPE_TERMINATORS = [
    "tapi", "namun", "tetapi", "melainkan", "sekarang", "saat ini"
]

# Batas klausa: berhenti mundur begitu ketemu salah satu karakter ini,
# supaya negasi di kalimat SEBELUMNYA tidak ikut memengaruhi kalimat
# berikutnya yang sebenarnya tidak dinegasikan. Koma SENGAJA tidak
# dimasukkan supaya daftar seperti "tidak ada keluhan mual, muntah,
# atau pusing" tetap dianggap satu klausa (satu cakupan negasi).
CLAUSE_BOUNDARY_CHARS = ".;:\n"


def _clause_before(text: str, start_idx: int) -> str:
    """Ambil potongan teks dari batas klausa terakhir sampai posisi start_idx."""
    idx = start_idx
    while idx > 0 and text[idx - 1] not in CLAUSE_BOUNDARY_CHARS:
        idx -= 1
    return text[idx:start_idx]

def _is_excluded(text: str, start_idx: int) -> bool:
    """Mengecek apakah entitas terkena efek negasi atau riwayat masa lalu."""
    clause = _clause_before(text, start_idx).lower()
    
    # Cari posisi terakhir kata eksklusi
    last_cue_pos = -1
    for cue in EXCLUSION_CUES:
        pos = clause.rfind(cue)
        if pos > last_cue_pos:
            last_cue_pos = pos
            
    # Cari posisi terakhir kata pemutus (terminator)
    last_terminator_pos = -1
    for term in SCOPE_TERMINATORS:
        pos = clause.rfind(term)
        if pos > last_terminator_pos:
            last_terminator_pos = pos
            
    # Entitas dibuang JIKA ada kata eksklusi, DAN tidak ada kata "tapi/sekarang" setelahnya
    return last_cue_pos > last_terminator_pos

def _is_negated(text: str, start_idx: int) -> bool:
    clause = _clause_before(text, start_idx).lower()
    return any(cue in clause for cue in NEGATION_CUES)


def _filter_negated(entities: dict, text: str) -> dict:
    """
    Buang entitas yang posisinya di teks didahului kata negasi dalam
    klausa yang sama. Dicek lewat text.find() -- heuristik sederhana,
    bisa meleset kalau kata yang sama muncul >1 kali dengan status
    negasi berbeda dalam satu teks (kasus jarang, cukup untuk prototipe).
    """
    filtered = {}
    text_lower = text.lower()
    for label, items in entities.items():
        keep = []
        for item in items:
            pos = text_lower.find(item.lower())
            # Panggil fungsi yang baru _is_excluded
            if pos != -1 and _is_excluded(text, pos):
                continue
            keep.append(item)
        filtered[label] = keep
    return filtered


def merge_entities(model_entities: dict, text: str) -> dict:
    """
    Gabungkan hasil model publik dengan hasil regex untuk GEJALA, PENYAKIT,
    OBAT, TINDAKAN, dan LOKASI. Setelah digabung, entitas yang dinegasikan
    di teks disaring keluar.
    """
    merged = {k: list(v) for k, v in model_entities.items()}

    merged["GEJALA"] = _dedupe(merged.get("GEJALA", []) + extract_gejala_regex(text))
    merged["PENYAKIT"] = _dedupe(merged.get("PENYAKIT", []) + extract_penyakit_regex(text))
    merged["OBAT"] = _dedupe(merged.get("OBAT", []) + extract_obat_regex(text))
    merged["TINDAKAN"] = _dedupe(merged.get("TINDAKAN", []) + extract_tindakan_regex(text))
    merged["LOKASI"] = _dedupe(merged.get("LOKASI", []) + extract_lokasi_regex(text)) # <-- Tambahan baru

    merged = _filter_negated(merged, text)

    return merged