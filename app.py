import os, json, joblib
from flask import Flask, render_template, request, jsonify
from app_text import clean_text

app = Flask(__name__)
BERT_DIR, SK_MODEL, MAX_LEN = "indobert-gojek-final", "model_sentimen.joblib", 64
model = tokenizer = sk = None

if os.path.isdir(BERT_DIR):                      # prioritas 1: IndoBERT hasil notebook
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
    MODEL_NAME = "IndoBERT"
else:                                            # prioritas 2: TF-IDF + Logistic Regression (train.py)
    sk = joblib.load(SK_MODEL)
    MODEL_NAME = "TF-IDF + Logistic Regression"
print("Model aktif:", MODEL_NAME)

METRICS = json.load(open("metrics.json")) if os.path.exists("metrics.json") else None

def predict(text):
    clean = clean_text(text)
    if model is not None:
        enc = tokenizer(clean, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)[0].tolist()
        labels = [model.config.id2label[i] for i in range(len(probs))]
    else:
        probs = sk.predict_proba([clean])[0].tolist()
        labels = list(sk.classes_)
    best = max(range(len(probs)), key=probs.__getitem__)
    return {"text": text, "label": labels[best], "confidence": round(probs[best] * 100, 1),
            "probs": {l: round(p * 100, 1) for l, p in zip(labels, probs)}}

@app.route("/")
def index():
    return render_template("index.html", model_name=MODEL_NAME, m=METRICS)

@app.route("/predict", methods=["POST"])
def predict_api():
    texts = [t.strip() for t in (request.get_json(silent=True) or {}).get("texts", []) if t.strip()]
    if not texts:
        return jsonify(error="Teks ulasan kosong."), 400
    return jsonify(results=[predict(t) for t in texts[:50]])

if __name__ == "__main__":
    app.run(debug=False, port=5000)
