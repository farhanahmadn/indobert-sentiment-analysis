import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from tqdm.auto import tqdm

# ==========================================
# KONFIGURASI GLOBAL
# ==========================================
DATA_PATH = "data/PRDECT-ID Dataset.csv"
MODEL_NAME = "indobenchmark/indobert-base-p2"
SAVE_DIR = "saved_model"
OUTPUT_DIR = "outputs"

MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 5e-6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Buat folder output jika belum ada
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# KELAS DATASET
# ==========================================
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ==========================================
# FUNGSI TRAINING & EVALUASI
# ==========================================
def train_epoch(model, data_loader, optimizer, device, n_examples):
    model = model.train()
    losses = []
    correct_predictions = 0

    for d in tqdm(data_loader, desc="Training"):
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return correct_predictions.double() / n_examples, np.mean(losses)

def eval_model(model, data_loader, device, n_examples):
    model = model.eval()
    losses = []
    correct_predictions = 0
    all_preds = []
    all_labels_real = []

    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())

            all_preds.extend(preds.cpu().numpy())
            all_labels_real.extend(labels.cpu().numpy())

    return correct_predictions.double() / n_examples, np.mean(losses), all_preds, all_labels_real

# ==========================================
# MAIN PIPELINE
# ==========================================
def main():
    print(f"🚀 Memulai pipeline di device: {DEVICE}")

    # 1. Load dan Preprocess Data
    df = pd.read_csv(DATA_PATH)
    df = df[['Customer Review', 'Sentiment']].dropna()

    label_mapping = {'Negative': 0, 'Positive': 1}
    df['Sentiment'] = df['Sentiment'].map(label_mapping)
    df = df.dropna(subset=['Sentiment'])
    df['Sentiment'] = df['Sentiment'].astype(int)

    print("\n=== DISTRIBUSI DATASET ===")
    print(f"Total Data            : {df.shape[0]}")
    print(f"Jumlah Positif (1)    : {df[df['Sentiment'] == 1].shape[0]}")
    print(f"Jumlah Negatif (0)    : {df[df['Sentiment'] == 0].shape[0]}")

    # 2. Split Dataset
    all_texts = df['Customer Review'].astype(str).tolist()
    all_labels = df['Sentiment'].tolist()

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        all_texts, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    # 3. Setup Model, Tokenizer, dan DataLoader
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    train_loader = DataLoader(SentimentDataset(train_texts, train_labels, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SentimentDataset(val_texts, val_labels, tokenizer, MAX_LEN), batch_size=BATCH_SIZE)
    test_loader = DataLoader(SentimentDataset(test_texts, test_labels, tokenizer, MAX_LEN), batch_size=BATCH_SIZE)

    # 4. Training Loop
    history_train_loss, history_val_loss = [], []
    best_val_acc = 0

    print("\n=== MEMULAI TRAINING ===")
    for epoch in range(EPOCHS):
        print(f'\\nEpoch {epoch + 1}/{EPOCHS}')
        print('-' * 10)

        train_acc, train_loss = train_epoch(model, train_loader, optimizer, DEVICE, len(train_texts))
        print(f'Train loss: {train_loss:.4f} | Train accuracy: {train_acc:.4f}')

        val_acc, val_loss, _, _ = eval_model(model, val_loader, DEVICE, len(val_texts))
        print(f'Val loss:   {val_loss:.4f} | Val accuracy:   {val_acc:.4f}')

        history_train_loss.append(train_loss)
        history_val_loss.append(val_loss)

        # Simpan model terbaik
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)

    # 5. Evaluasi pada Test Set
    print("\n=== EVALUASI DATA TEST ===")
    model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(DEVICE)
    test_acc, _, y_pred, y_test = eval_model(model, test_loader, DEVICE, len(test_texts))
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')

    print(f"Akurasi  : {test_acc:.4f}")
    print(f"Presisi  : {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    # 6. Visualisasi & Simpan Grafik
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negatif', 'Positif'], yticklabels=['Negatif', 'Positif'])
    plt.ylabel('Label Asli')
    plt.xlabel('Prediksi')
    plt.title('Confusion Matrix')
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
    plt.close()

    epochs_range = range(1, EPOCHS + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history_train_loss, label='Train Loss', marker='o', color='blue')
    plt.plot(epochs_range, history_val_loss, label='Validation Loss', marker='s', color='orange')
    plt.title('Pergerakan Model Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.xticks(epochs_range)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f"{OUTPUT_DIR}/loss_plot.png")
    plt.close()

    print(f"\n✅ Training selesai! Model disimpan di '{SAVE_DIR}' dan grafik di '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()