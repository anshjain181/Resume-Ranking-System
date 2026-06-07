import os
import json
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# -------------------------------
# AUTO COLUMN DETECTION
# -------------------------------
TEXT_CANDIDATES = ["resume", "resume_str", "resume_text", "text", "Resume"]
LABEL_CANDIDATES = ["category", "Category", "job_title", "Job Title", "label"]

def detect_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


# -------------------------------
# LOAD DATASET
# -------------------------------
def load_data(file_path, text_column=None, label_column=None):
    print(f"Loading dataset from: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except:
        df = pd.read_csv(file_path, encoding="latin-1")

    print("Columns found:", df.columns.tolist())

    # Auto detect columns if not provided
    if not text_column:
        text_column = detect_column(df.columns, TEXT_CANDIDATES)
    if not label_column:
        label_column = detect_column(df.columns, LABEL_CANDIDATES)

    if text_column is None or label_column is None:
        raise ValueError("❌ Could not detect text/label columns. Please specify manually.")

    print(f"Using text column: {text_column}")
    print(f"Using label column: {label_column}")

    # Clean data
    df = df[[text_column, label_column]].dropna()
    df[text_column] = df[text_column].astype(str)

    # Reduce size if too large
    if len(df) > 10000:
        df = df.sample(n=10000, random_state=42)

    return df, text_column, label_column


# -------------------------------
# TOKENIZATION
# -------------------------------
def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )


# -------------------------------
# METRICS
# -------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
    }


# -------------------------------
# MAIN TRAIN FUNCTION
# -------------------------------
def train(args):

    df, text_col, label_col = load_data(
        args.input_csv,
        args.text_column,
        args.label_column
    )

    # Encode labels
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df[label_col])

    num_labels = len(label_encoder.classes_)
    print(f"Number of classes: {num_labels}")

    # Train-test split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # Convert to HF dataset
    train_dataset = Dataset.from_pandas(
        train_df[[text_col, "label"]].rename(columns={text_col: "text"})
    )
    val_dataset = Dataset.from_pandas(
        val_df[[text_col, "label"]].rename(columns={text_col: "text"})
    )

    # Load model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels
    )

    # Tokenize
    train_dataset = train_dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    val_dataset = val_dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)

    # Training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        logging_dir="./logs"
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Save model
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save label mapping
    label_map = dict(enumerate(label_encoder.classes_))
    with open(os.path.join(args.output_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=4)

    print("✅ Training completed and model saved!")


# -------------------------------
# ARGUMENTS
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_dir", default="./models/job_title_classifier")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--text_column", default=None)
    parser.add_argument("--label_column", default=None)

    args = parser.parse_args()

    train(args)