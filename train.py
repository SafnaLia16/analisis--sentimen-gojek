"""Latih model sentimen dari CSV ulasan Gojek -> model_sentimen.joblib + metrics.json"""
import re, json, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from app_text import clean_text

df = pd.read_csv("ulasan_com_gojek_app.csv")[["Ulasan", "Rating"]].dropna().drop_duplicates()
df["clean"] = df["Ulasan"].apply(clean_text)
df = df[df["clean"].str.split().str.len() > 3]                      # buang ulasan <= 3 kata (seperti notebook)
df["label"] = df["Rating"].apply(lambda s: "negatif" if s <= 2 else "netral" if s == 3 else "positif")
print(df["label"].value_counts())

Xtr, Xte, ytr, yte = train_test_split(df["clean"], df["label"], test_size=0.15,
                                      stratify=df["label"], random_state=42)
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000),
                     LogisticRegression(max_iter=1000, class_weight="balanced", C=3))
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
rep = classification_report(yte, pred, output_dict=True, digits=4)
print(classification_report(yte, pred, digits=4))
labels = ["negatif", "netral", "positif"]
json.dump({"n_data": len(df), "n_test": len(Xte), "accuracy": rep["accuracy"], "f1_macro": rep["macro avg"]["f1-score"],
           "dist": df["label"].value_counts().to_dict(), "labels": labels,
           "cm": confusion_matrix(yte, pred, labels=labels).tolist()}, open("metrics.json", "w"))
joblib.dump(pipe, "model_sentimen.joblib")
