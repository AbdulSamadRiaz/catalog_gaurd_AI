
import pandas as pd

# Load both catalogues
store = pd.read_csv("data/CatalogGuard_Store_Catalog.csv")
supplier = pd.read_csv("data/CatalogGuard_Supplier_Catalog.csv")

# Convert Product_ID to string
store_ids = set(store["Product_ID"].astype(str))
supplier_ids = set(supplier["Product_ID"].astype(str))

# Find matching and missing IDs
matching_ids = store_ids.intersection(supplier_ids)

store_only = store_ids - supplier_ids
supplier_only = supplier_ids - store_ids

# Display results
print("STORE PRODUCTS:", len(store_ids))
print("SUPPLIER PRODUCTS:", len(supplier_ids))

print("MATCHING PRODUCT IDs:", len(matching_ids))
print("ONLY IN STORE:", len(store_only))
print("ONLY IN SUPPLIER:", len(supplier_only))

print("\nFIRST 10 MATCHING IDs:")
print(list(sorted(matching_ids))[:10])
