
import pandas as pd
import numpy as np

# 1. Load both catalogues
store = pd.read_csv("data/CatalogGuard_Store_Catalog.csv")
supplier = pd.read_csv("data/CatalogGuard_Supplier_Catalog.csv")

# 2. Create positive pairs using matching Product_ID
positive_pairs = store.merge(
    supplier,
    on="Product_ID",
    suffixes=("_store", "_supplier")
)

positive_pairs["label"] = 1

# 3. Prepare negative pairs
rng = np.random.default_rng(42)

negative_pairs = []

matched_store = store[
    store["Product_ID"].isin(positive_pairs["Product_ID"])
]

supplier_records = supplier.to_dict("records")

for _, store_row in matched_store.iterrows():

    # Select supplier products with a different ID
    candidates = [
        row for row in supplier_records
        if row["Product_ID"] != store_row["Product_ID"]
    ]

    # Randomly select one different product
    supplier_row = candidates[
        rng.integers(0, len(candidates))
    ]

    pair = {}

    for column in store.columns:
        pair[column + "_store"] = store_row[column]

    for column in supplier.columns:
        pair[column + "_supplier"] = supplier_row[column]

    pair["label"] = 0

    negative_pairs.append(pair)

negative_pairs = pd.DataFrame(negative_pairs)

# 4. Combine positive and negative pairs
dataset = pd.concat(
    [positive_pairs, negative_pairs],
    ignore_index=True
)

# 5. Shuffle the dataset
dataset = dataset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 6. Save the dataset
dataset.to_csv(
    "data/labeled_product_pairs.csv",
    index=False
)

# 7. Display results
print("Dataset created successfully!")
print("Total pairs:", len(dataset))
print("\nLabel distribution:")
print(dataset["label"].value_counts())

print("\nFirst five pairs:")
print(dataset.head())
    