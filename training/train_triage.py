"""
Fine-tuning IndoBERT untuk Caregiver-Aware Triage (multi-label classification).

Jalankan dari root folder ai-service/:
  python -m training.train_triage

Dataset: training/data/triage_sample.jsonl
Format tiap baris: {"text": "...", "labels": [0/1, 0/1, 0/1]}
Urutan label mengikuti config.TRIAGE_LABELS:
  [rentan_lupa_instruksi, datang_tanpa_pendamping, perlu_komunikasi_perlahan]

CATATAN: dataset contoh di sini hanya 16 baris -- cukup untuk memastikan
pipeline training & ekspor berjalan (smoke test), TAPI belum representatif
untuk produksi. Perlu diperbanyak dengan data anamnesis riil/sintetis
sebelum dipakai di luar demo hackathon.
"""

import argparse
import json
import os

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from config import BASE_MODEL_NAME, TRIAGE_LABELS, TRIAGE_MODEL_DIR

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "triage_sample.jsonl")
PT_OUTPUT_DIR = TRIAGE_MODEL_DIR.replace("-onnx", "-pt")


def load_data(path: str) -> Dataset:
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            # Konversi ke float di sini agar dataset langsung mengenalinya sebagai desimal
            labels.append([float(x) for x in row["labels"]]) 
    return Dataset.from_dict({"text": texts, "labels": labels})


def main(data_path: str):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    dataset = load_data(data_path)

    def tokenize(batch):
        enc = tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
        enc["labels"] = batch["labels"]
        return enc

    dataset = dataset.map(tokenize, batched=True)
    split = dataset.train_test_split(test_size=0.2, seed=42)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(TRIAGE_LABELS),
        problem_type="multi_label_classification",
    )

    args = TrainingArguments(
        output_dir=os.path.join(os.path.dirname(__file__), "checkpoints", "triage"),
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=2,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
    )

    trainer.train()

    os.makedirs(PT_OUTPUT_DIR, exist_ok=True)
    trainer.save_model(PT_OUTPUT_DIR)
    tokenizer.save_pretrained(PT_OUTPUT_DIR)
    print(f"Selesai. Model PyTorch tersimpan di: {PT_OUTPUT_DIR}")
    print("Lanjutkan dengan: python -m training.export_onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default=DATA_PATH,
        help="Path ke file jsonl (default: dataset contoh kecil bawaan)"
    )
    args = parser.parse_args()
    main(args.data)
