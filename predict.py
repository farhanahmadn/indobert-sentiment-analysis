import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# KONFIGURASI
# ==========================================
SAVE_DIR = "saved_model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def prediksi_sentimen(texts, model, tokenizer, device):
    model.eval()
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1)
        predictions = torch.argmax(probs, dim=1)

    label_map = {0: "NEGATIF", 1: "POSITIF"}
    
    hasil = []
    for i, text in enumerate(texts):
        pred_label = label_map[predictions[i].item()]
        confidence = probs[i][predictions[i]].item() * 100
        hasil.append({
            "teks": text,
            "prediksi": pred_label,
            "keyakinan": confidence
        })

    return hasil

if __name__ == "__main__":
    try:
        print(f"Memuat model dari '{SAVE_DIR}'...")
        tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(DEVICE)
    except Exception as e:
        print(f"Error memuat model: {e}")
        print("Pastikan Anda sudah menjalankan 'train.py' terlebih dahulu.")
        exit()

    # Data Baru (Bisa dimodifikasi sesuai keinginan)
    data_baru = [
        "Barangnya oke, original, tapi pengirimannya tidak sesuai waktu, lama bangettt!",
        "Kecewa banget, paket beda tapi transaksi gabisa dibatalin. Tolong CS nya dibenerin dong!",
        "Penjual judes, mana barangnya ga sesuai lagi.",
        "Awalnya ragu mau beli, tapi ternyata barangnya ori. Top deh!",
        "Seller ramah dan baik, pengiriman cepat."
    ]

    hasil_prediksi = prediksi_sentimen(data_baru, model, tokenizer, DEVICE)

    print("\n=== HASIL PREDIKSI DATA BARU ===")
    for item in hasil_prediksi:
        print(f"Teks      : \"{item['teks']}\"")
        print(f"Prediksi  : {item['prediksi']} (Keyakinan: {item['keyakinan']:.2f}%)")
        print("-" * 60)