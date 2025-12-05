import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

MODEL = "google/flan-t5-small"
OUT_DIR = "models/nlp_t5"
NUM_EPOCHS = 3

def preprocess_batch(examples, tokenizer):
    """
    Batched preprocessing that produces instruction-style inputs for FLAN
    and target strings in the format: `label: <0/1> ||| feedback: <text>`
    """
    inputs = []
    targets = []

    # examples contains lists for each column when batched=True
    for s, r, lab, fb in zip(examples["student"], examples["reference"], examples["label"], examples["feedback"]):
        inp = (
            "Task: Evaluate whether the student explanation matches the reference.\n"
            "Return in format: label: <0/1> ||| feedback: <text>\n\n"
            f"student: {s}\n"
            f"reference: {r}\n"
        )
        tgt = f"label: {lab} ||| feedback: {fb}"

        inputs.append(inp)
        targets.append(tgt)

    model_in = tokenizer(inputs, truncation=True, padding="max_length", max_length=256)
    model_out = tokenizer(targets, truncation=True, padding="max_length", max_length=128)
    model_in["labels"] = model_out["input_ids"]
    return model_in

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading tokenizer & model:", MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

    print("Loading dataset from data/nlp/*.jsonl")
    ds = load_dataset("json", data_files={
        "train": "data/nlp/train.jsonl",
        "validation": "data/nlp/val.jsonl"
    })

    # Tokenize / preprocess in batches
    tokenized = ds.map(
        lambda batch: preprocess_batch(batch, tokenizer),
        batched=True,
        remove_columns=ds["train"].column_names
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    args = Seq2SeqTrainingArguments(
        output_dir=OUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        logging_steps=10,
        evaluation_strategy="epoch",
        save_total_limit=2,
        predict_with_generate=True,
        fp16=False
    )

    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        data_collator=collator,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"]
    )

    print("Starting training...")
    trainer.train()

    # Explicit evaluation (some environments might need it)
    try:
        eval_metrics = trainer.evaluate()
        print("Eval metrics:", eval_metrics)
    except Exception as e:
        print("Evaluation not supported or failed:", e)

    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"Saved model & tokenizer to {OUT_DIR}")

if __name__ == "__main__":
    main()
