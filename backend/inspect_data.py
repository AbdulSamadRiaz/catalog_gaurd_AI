
import pandas as pd

# Read both catalogue files
store = pd.read_csv("data/CatalogGuard_Store_Catalog.csv")
supplier = pd.read_csv("data/CatalogGuard_Supplier_Catalog.csv")

# Display dataset information
print("STORE CATALOGUE")
print("Shape:", store.shape)
print("Columns:", store.columns.tolist())
print(store.head())

print("\nSUPPLIER CATALOGUE")
print("Shape:", supplier.shape)
print("Columns:", supplier.columns.tolist())
print(supplier.head())
