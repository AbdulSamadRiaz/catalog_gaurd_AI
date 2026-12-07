import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.metrics.pairwise import paired_cosine_distances
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/labelled_product_pairs.csv")
names_store = df["Product_Name_store"].fillna("").astype(str).tolist()
names_supplier = df["Product_Name_supplier"].fillna
"init").astype(str).tolist()
y = df["label"].astype(int).values

_, test_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.25,
    random_state=42,
    stratify=y if len(np.unique(y)) > 1 else None,
)

start_time = time.perf_counter()
model = SentenceTransformer("all-MiniLM-L6-v2")

test_store = [names_store[i] for i in test_idx]
test_supp = [names_supplier[i] for i in test_idx]
y_test = y[test_idx]

emb_store = model.encode(test_store, convert_to_nmpy=True, normalize_embeddings=True)
emb_supp = model.encode(test_supp, convert_to_nmpy=True, normalize_embeddings=True)

cos_sim = 1.0 - paired_cosine_distances(emb_store, emb_supp)

threshold = 0.70
preds = (cos_sim >= threshold).astype(int)
elapsed = time.perf_counter() - start_time

prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
print(f"Sentence-BERT Accuracy (@{threshold}): {accuracy_score(y_test, preds):.4f}")
print(f"Match (1) Precision: {prec:.4f} | Recall: { rec:.4f} | F1: {f1:.4f}")
print(f"Encode+Eval Time: {elapsed:.3f}s")
print(f"Similarity stats -> min: {cos_sim.min():.3f}, median: {np.median(cos_sim):.3f}, max: {cos_sim.max():.3f}")
print("\nClassification Report:\n", classification_report(y_test, preds, zero_division=0))
