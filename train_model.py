import pandas as pd
import torch
import re
import numpy as np
import pickle
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from tqdm import tqdm

# =========================
# CLEAN TEXT FUNCTION
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)           # remove emails
    text = re.sub(r'http\S+|www\S+', ' ', text)   # remove urls
    text = re.sub(r'\d+', ' ', text)              # remove numbers
    text = re.sub(r'[^a-z\s]', ' ', text)         # remove special characters
    text = re.sub(r'\s+', ' ', text).strip()      # remove extra spaces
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

# Filter top 8 categories
top_categories = df['Category'].value_counts().nlargest(8).index
df = df[df['Category'].isin(top_categories)]

df['Resume'] = df['Resume'].apply(clean_text)

# Encode labels
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['Category'])

texts = df['Resume'].tolist()
labels = df['label'].tolist()

# Train-test split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# =========================
# MODEL SETUP
# =========================
tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilroberta-base",
    num_labels=len(label_encoder.classes_)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Compute class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

# Optimizer
optimizer = AdamW(model.parameters(), lr=3e-5)

# =========================
# TRAINING LOOP WITH BEST MODEL SAVING
# =========================
epochs = 15
batch_size = 32
train_acc_list = []
val_acc_list = []

best_val_acc = 0.0
best_model_path = "models/best_model"

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")

    # Shuffle training data
    indices = np.random.permutation(len(train_texts))
    train_texts = [train_texts[i] for i in indices]
    train_labels = [train_labels[i] for i in indices]

    model.train()
    train_preds, train_true = [], []

    for i in tqdm(range(0, len(train_texts), batch_size), desc="Training"):
        batch_texts = train_texts[i:i+batch_size]
        batch_labels = train_labels[i:i+batch_size]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        batch_labels_tensor = torch.tensor(batch_labels).to(device)

        outputs = model(**inputs, labels=batch_labels_tensor)
        loss = outputs.loss
        logits = outputs.logits

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        train_preds.extend(preds)
        train_true.extend(batch_labels)

    train_acc = accuracy_score(train_true, train_preds)
    train_acc_list.append(train_acc)

    # =========================
    # VALIDATION
    # =========================
    model.eval()
    val_preds, val_true = [], []

    with torch.no_grad():
        for i in range(0, len(val_texts), batch_size):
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

            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            val_preds.extend(preds)
            val_true.extend(batch_labels)

    val_acc = accuracy_score(val_true, val_preds)
    val_acc_list.append(val_acc)

    print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # =========================
    # SAVE BEST MODEL
    # =========================
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        model.save_pretrained(best_model_path)
        tokenizer.save_pretrained(best_model_path)
        with open(f"{best_model_path}/label_encoder.pkl", "wb") as f:
            pickle.dump(label_encoder, f)
        print(f"✅ Best model saved at epoch {epoch+1} with Val Acc: {val_acc:.4f}")

# =========================
# PLOT ACCURACY
# =========================
plt.figure()
plt.plot(range(1, epochs+1), train_acc_list, label="Train Accuracy")
plt.plot(range(1, epochs+1), val_acc_list, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Over Epochs")
plt.legend()
plt.savefig("accuracy_graph.png", dpi=300)
plt.show()

print("\n🎉 Training complete! Best model saved in:", best_model_path)