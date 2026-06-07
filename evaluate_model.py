import pandas as pd
import torch
import pickle
import numpy as np
import re

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm   # ✅ progress bar

# =========================
# CLEAN TEXT (SAME AS TRAINING)
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/Resume.csv")

for col in df.columns:
    if 'resume' in col.lower():
        resume_col = col

df = df[[resume_col, 'Category']].dropna()
df = df.rename(columns={resume_col: 'Resume'})

# Load label encoder
with open("models/best_model/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# 🔥 KEEP ONLY TRAINED CATEGORIES
df = df[df['Category'].isin(label_encoder.classes_)]

df['Resume'] = df['Resume'].apply(clean_text)

df['label'] = label_encoder.transform(df['Category'])

texts = df['Resume'].tolist()
labels = df['label'].tolist()

# =========================
# SAME SPLIT AS TRAINING
# =========================
_, val_texts, _, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# =========================
# LOAD MODEL
# =========================
model_path = "models/best_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# =========================
# PREDICTIONS WITH PROGRESS BAR
# =========================
y_true = []
y_pred = []

batch_size = 16

for i in tqdm(range(0, len(val_texts), batch_size), desc="Evaluating"):
    batch_texts = val_texts[i:i+batch_size]
    batch_labels = val_labels[i:i+batch_size]

    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

    y_pred.extend(preds)
    y_true.extend(batch_labels)

# =========================
# METRICS
# =========================
acc = accuracy_score(y_true, y_pred)
print(f"\n✅ Validation Accuracy: {acc:.4f}")

print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12,10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xticks(rotation=90)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig("confusion_matrix_final.png", dpi=300)
plt.show()

# =========================
# PLOT ACCURACY
# =========================
epochs = 4
train_acc_list = [ 0.12,0.38,0.87,0.91]
val_acc_list = [0.12,0.83,0.92,0.94]
plt.figure()
plt.plot(range(1, epochs+1), train_acc_list, label="Train Accuracy")
plt.plot(range(1, epochs+1), val_acc_list, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Over Epochs")
plt.legend()
plt.savefig("accuracy_graph.png", dpi=300)
plt.show()