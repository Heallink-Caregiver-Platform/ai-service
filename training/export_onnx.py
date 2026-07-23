"""
Ekspor model kerentanan sosial (triage) hasil fine-tuning ke ONNX, lalu
kuantisasi dinamis (int8) supaya inferensi di CPU server Puskesmas ringan.

Catatan: model NER klinis TIDAK perlu diekspor di sini -- kita pakai
model publik mfaruqi/indonesian-medical-ner langsung lewat transformers
pipeline (lihat inference/clinical_ner.py), tidak ada training/ekspor
yang perlu dilakukan untuk itu.

Jalankan dari root folder ai-service/ SETELAH train_triage.py:
  python -m training.export_onnx

Hasil ada di models/triage-indobert-onnx/model.onnx -- inference/triage.py
otomatis memuat file ini saat FastAPI start.
"""

print("DEBUG 1: File mulai dibaca")
import os
from pathlib import Path
print("DEBUG 2: OS & Path aman")

from transformers import AutoTokenizer
print("DEBUG 3: Transformers aman")

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
print("DEBUG 4: Optimum ONNX aman")

from config import TRIAGE_MODEL_DIR
print("DEBUG 5: Config aman")

PT_DIR = TRIAGE_MODEL_DIR.replace("-onnx", "-pt")


def main():
    if not os.path.exists(PT_DIR):
        print(f"[skip] {PT_DIR} belum ada. Jalankan `python -m training.train_triage` dulu.")
        return

    Path(TRIAGE_MODEL_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Mengekspor {PT_DIR} -> ONNX ...")
    model = ORTModelForSequenceClassification.from_pretrained(PT_DIR, export=True)
    tokenizer = AutoTokenizer.from_pretrained(PT_DIR)
    model.save_pretrained(TRIAGE_MODEL_DIR)
    tokenizer.save_pretrained(TRIAGE_MODEL_DIR)

    try:
        print("Melakukan kuantisasi dinamis (int8) ...")
        quantizer = ORTQuantizer.from_pretrained(TRIAGE_MODEL_DIR)
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=TRIAGE_MODEL_DIR, quantization_config=qconfig)

        quantized_path = Path(TRIAGE_MODEL_DIR) / "model_quantized.onnx"
        final_path = Path(TRIAGE_MODEL_DIR) / "model.onnx"
        if quantized_path.exists():
            quantized_path.replace(final_path)
        print(f"Model terkuantisasi & siap dipakai: {final_path}")
    except Exception as e:
        print(f"[warning] Kuantisasi gagal ({e}), tetap pakai model ONNX non-kuantisasi.")


if __name__ == "__main__":
    main()
