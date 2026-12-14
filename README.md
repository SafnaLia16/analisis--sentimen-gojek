# Analisis Sentimen Ulasan Gojek (Flask)

## Jalankan web
```
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:5000

Model bawaan: TF-IDF + Logistic Regression (`model_sentimen.joblib`), dilatih dari 100.000 ulasan.
Latih ulang: taruh `ulasan_com_gojek_app.csv` di folder ini, lalu `python train.py`.

## Pakai IndoBERT (opsional, biasanya lebih akurat)
Setelah training di notebook (Colab/Kaggle dengan GPU):
```python
trainer.save_model('indobert-gojek-final')
tokenizer.save_pretrained('indobert-gojek-final')
!zip -r indobert-gojek-final.zip indobert-gojek-final
```
Ekstrak foldernya di samping `app.py` (dan `pip install torch transformers`). Web otomatis memakainya.
