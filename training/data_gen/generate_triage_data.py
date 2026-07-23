"""
Generator dataset sintetis untuk Caregiver-Aware Triage.

Tidak ada dataset publik untuk "kerentanan sosial lansia" -- ini memang
konsep baru dari HealLink, jadi labelnya HARUS dibuat sendiri. Di sini,
label diturunkan otomatis dari kombinasi frasa & data terstruktur yang
dipilih saat generate, bukan dari anotasi manual satu-satu.

Jalankan dari root folder ai-service/:
  python -m training.data_gen.generate_triage_data --n 300

Hasil: training/data/triage_generated.jsonl. File ini punya field ekstra
(age, came_alone, dst) di luar "text"/"labels" -- train_triage.py hanya
membaca "text" dan "labels", jadi aman, field ekstra berguna untuk
membangun contoh payload endpoint /triage saat pengujian.
"""

import argparse
import json
import os
import random

from .vocab_triage import (
    FORGET_PHRASES, ALONE_PHRASES, ACCOMPANIED_PHRASES, CALM_COMM_PHRASES, NEUTRAL_PHRASES,
)

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "triage_generated.jsonl")


def generate_one():
    age = random.randint(55, 92)
    came_alone = random.random() < 0.5
    late_control = random.random() < 0.35
    lives_alone = random.random() < 0.3

    phrases = []

    forget_flag = (late_control and random.random() < 0.7) or (random.random() < 0.25)
    if forget_flag:
        phrases.append(random.choice(FORGET_PHRASES))

    if came_alone:
        phrases.append(random.choice(ALONE_PHRASES))
    else:
        phrases.append(random.choice(ACCOMPANIED_PHRASES))

    calm_flag = (age >= 75 or lives_alone) and random.random() < 0.6
    if calm_flag:
        phrases.append(random.choice(CALM_COMM_PHRASES))

    if len(phrases) == 1 and not forget_flag and not came_alone and not calm_flag:
        phrases.append(random.choice(NEUTRAL_PHRASES))

    text = "Pasien " + ", ".join(phrases) + "."

    # Urutan label mengikuti config.TRIAGE_LABELS:
    # [rentan_lupa_instruksi, datang_tanpa_pendamping, perlu_komunikasi_perlahan]
    labels = [
        1 if (forget_flag or late_control) else 0,
        1 if came_alone else 0,
        1 if calm_flag else 0,
    ]

    return {
        "text": text,
        "labels": labels,
        "age": age,
        "came_alone": came_alone,
        "late_control_history": late_control,
        "lives_alone": lives_alone,
    }


def main(n: int):
    random.seed(42)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    seen = set()
    written = 0
    attempts = 0

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        while written < n and attempts < n * 30:
            attempts += 1
            row = generate_one()
            key = row["text"]
            if key in seen:
                continue
            seen.add(key)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Selesai. {written} baris (unik) ditulis ke {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300, help="Jumlah contoh yang mau digenerate")
    args = parser.parse_args()
    main(args.n)
