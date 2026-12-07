from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

torch.manual_seed(42)
np.random.seed(42)

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "backend" else HERE
DATA_DIR = PROJECT_ROOT / "data"


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.ParserError:
        return pd.read_csv(path, engine="python", on_bad_lines="skip")


def find_id_col(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.strip().lower() in ("product_id", "id", "sku"):
            return col
    raise KeyError(f"No ID column found in {list(df.columns)}")


def word_jaccard(a: str, b: str) -> float:
    sa = set(str(a).lower().split())
    sb = set(str(b).lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def build_balanced_pairs() -> pd.DataFrame:
    store = safe_read_csv(DATA_DIR / "CatalogGuard_Store_Catalog.csv")
    supplier = safe_read_csv(DATA_DIR / "CatalogGuard_Supplier_Catalog.csv")

    s_id = find_id_col(store)
    p_id = find_id_col(supplier)

    cols = [
        "Product_ID_store",
        "Product_ID_supplier",
        "Product_Name_store",
        "Product_Name_supplier",
        "BrandName_store",
        "BrandName_supplier",
        "Category_store",
        "Category_supplier",
        "MRP_store",
        "MRP_supplier",
        "SellPrice_store",
        "SellPrice_supplier",
        "StockQuantity_store",
        "StockQuantity_supplier",
        "label",
    ]

    # Positive pairs: join on product ID
    pos_merged = store.merge(
        supplier,
        left_on=s_id,
        right_on=p_id,
        suffixes=("_store", "_supplier"),
    )
    pos_sample = pos_merged.sample(n=min(80, len(pos_merged)), random_state=42).copy()
    pos_sample["Product_ID_store"] = pos_sample[s_id]
    pos_sample["Product_ID_supplier"] = pos_sample[p_id]
    pos_sample["label"] = 1

    # Negative pairs: existing negatives + cross-sampled non-matching pairs
    existing_path = DATA_DIR / "labelled_product_pairs.csv"
    if existing_path.exists():
        existing = safe_read_csv(existing_path)
        existing["label"] = pd.to_numeric(existing["label"], errors="coerce")
        neg_pool = existing[existing["label"] == 0].copy()
    else:
        neg_pool = pd.DataFrame()

    if len(neg_pool) < 80:
        s_sub = store.sample(n=min(90, len(store)), random_state=10).reset_index(drop=True)
        p_sub = supplier.sample(n=min(90, len(supplier)), random_state=20).reset_index(drop=True)
        joined = pd.concat(
            [s_sub.add_suffix("_store"), p_sub.add_suffix("_supplier")],
            axis=1,
        )
        joined["Product_ID_store"] = joined[f"{s_id}_store"]
        joined["Product_ID_supplier"] = joined[f"{p_id}_supplier"]
        joined = joined[
            joined["Product_ID_store"].astype(str) != joined["Product_ID_supplier"].astype(str)
        ].copy()
        joined["label"] = 0
        neg_pool = pd.concat([neg_pool, joined], ignore_index=True)

    neg_sample = neg_pool.sample(n=min(80, len(neg_pool)), random_state=42).copy()
    neg_sample["label"] = 0

    for c in cols:
        if c not in pos_sample.columns:
            pos_sample[c] = ""
        if c not in neg_sample.columns:
            neg_sample[c] = ""

    balanced = (
        pd.concat([pos_sample[cols], neg_sample[cols]], ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    balanced.to_csv(DATA_DIR / "balanced_product_pairs.csv", index=False)
    return balanced


def extract_rf_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "id_exact_match": (
            df["Product_ID_store"].astype(str).str.strip()
            == df["Product_ID_supplier"].astype(str).str.strip()
        ).astype(int),
        "brand_match": (
            df["BrandName_store"].astype(str).str.strip().str.lower()
            == df["BrandName_supplier"].astype(str).str.strip().str.lower()
        ).astype(int),
        "category_match": (
            df["Category_store"].astype(str).str.strip().str.lower()
            == df["Category_supplier"].astype(str).str.strip().str.lower()
        ).astype(int),
        "name_jaccard": [
            word_jaccard(a, b)
            for a, b in zip(df["Product_Name_store"], df["Product_Name_supplier"])
        ],
        "sell_price_diff": (
            pd.to_numeric(df["SellPrice_store"], errors="coerce").fillna(0)
            - pd.to_numeric(df["SellPrice_supplier"], errors="coerce").fillna(0)
        ).abs(),
        "mrp_diff": (
            pd.to_numeric(df["MRP_store"], errors="coerce").fillna(0)
            - pd.to_numeric(df["MRP_supplier"], errors="coerce").fillna(0)
        ).abs(),
        "stock_diff": (
            pd.to_numeric(df["StockQuantity_store"], errors="coerce").fillna(0)
            - pd.to_numeric(df["StockQuantity_supplier"], errors="coerce").fillna(0)
        ).abs(),
    })


class SiameseProductNet(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, emb_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x1, x2):
        h1 = self.encoder(x1)
        h2 = self.encoder(x2)
        return self.classifier(torch.cat([torch.abs(h1 - h2), h1 * h2], dim=1)).squeeze(1)


def main():
    df = build_balanced_pairs()
    y = df["label"].astype(int).values
    print("Balanced pair counts:", pd.Series(y).value_counts().to_dict())

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, random_state=42, stratify=y
    )
    y_train, y_test = y[train_idx], y[test_idx]
    results = []

    # 1. Random Forest
    X_rf = extract_rf_features(df)
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_rf.iloc[train_idx], y_train)
    rf_preds = rf.predict(X_rf.iloc[test_idx])
    rf_time = time.perf_counter() - t0
    p, r, f1, _ = precision_recall_fscore_support(y_test, rf_preds, average="binary", zero_division=0)
    results.append({
        "Model": "Random Forest (ML)",
        "Accuracy": round(float(accuracy_score(y_test, rf_preds)), 4),
        "Precision": round(float(p), 4),
        "Recall": round(float(r), 4),
        "F1": round(float(f1), 4),
        "Time (s)": round(rf_time, 4),
    })

    # 2. Siamese NN
    t0 = time.perf_counter()
    vec = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
    train_names = pd.concat([
        df.iloc[train_idx]["Product_Name_store"].fillna("").astype(str),
        df.iloc[train_idx]["Product_Name_supplier"].fillna("").astype(str),
    ])
    vec.fit(train_names)
    Xs_tr = vec.transform(df.iloc[train_idx]["Product_Name_store"].fillna("").astype(str)).toarray()
    Xp_tr = vec.transform(df.iloc[train_idx]["Product_Name_supplier"].fillna("").astype(str)).toarray()
    Xs_te = vec.transform(df.iloc[test_idx]["Product_Name_store"].fillna("").astype(str)).toarray()
    Xp_te = vec.transform(df.iloc[test_idx]["Product_Name_supplier"].fillna("").astype(str)).toarray()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    siam = SiameseProductNet(input_dim=Xs_tr.shape[1], emb_dim=64).to(device)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(Xs_tr, dtype=torch.float32),
            torch.tensor(Xp_tr, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=32,
        shuffle=True,
    )
    opt = torch.optim.Adam(siam.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss()

    siam.train()
    for _ in range(30):
        for bs, bp, by in loader:
            bs, bp, by = bs.to(device), bp.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(siam(bs, bp), by)
            loss.backward()
            opt.step()

    siam.eval()
    with torch.no_grad():
        logits = siam(
            torch.tensor(Xs_te, dtype=torch.float32).to(device),
            torch.tensor(Xp_te, dtype=torch.float32).to(device),
        )
        siam_preds = (torch.sigmoid(logits).cpu().numpy() >= 0.5).astype(int)
    siam_time = time.perf_counter() - t0
    p, r, f1, _ = precision_recall_fscore_support(y_test, siam_preds, average="binary", zero_division=0)
    results.append({
        "Model": "Siamese NN (DL)",
        "Accuracy": round(float(accuracy_score(y_test, siam_preds)), 4),
        "Precision": round(float(p), 4),
        "Recall": round(float(r), 4),
        "F1": round(float(f1), 4),
        "Time (s)": round(siam_time, 4),
    })

    # 3. Sentence-BERT
    t0 = time.perf_counter()
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    te_s = df.iloc[test_idx]["Product_Name_store"].fillna("").astype(str).tolist()
    te_p = df.iloc[test_idx]["Product_Name_supplier"].fillna("").astype(str).tolist()
    emb_s = sbert.encode(te_s, convert_to_numpy=True, normalize_embeddings=True)
    emb_p = sbert.encode(te_p, convert_to_numpy=True, normalize_embeddings=True)
    cos_sim = 1.0 - paired_cosine_distances(emb_s, emb_p)
    sbert_preds = (cos_sim >= 0.70).astype(int)
    sbert_time = time.perf_counter() - t0
    p, r, f1, _ = precision_recall_fscore_support(y_test, sbert_preds, average="binary", zero_division=0)
    results.append({
        "Model": "Sentence-BERT (Transformer)",
        "Accuracy": round(float(accuracy_score(y_test, sbert_preds)), 4),
        "Precision": round(float(p), 4),
        "Recall": round(float(r), 4),
        "F1": round(float(f1), 4),
        "Time (s)": round(sbert_time, 4),
    })

    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()