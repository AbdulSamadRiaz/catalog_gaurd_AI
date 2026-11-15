import io
import bcrypt
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, EmailStr
from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.sql import func

# --- DATABASE SETUP ---
SQLALCHEMY_DATABASE_URL = "sqlite:///./catalogguard.db"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# --- DATABASE MODEL ---
class User(Base):
  __tablename__ = "users"
  id = Column(Integer, primary_key=True, index=True)
  email = Column(String, unique=True, index=True, nullable=False)
  hashed_password = Column(String, nullable=False)
  created_at = Column(DateTime(timezone=True), server_default=func.now())


Base.metadata.create_all(bind=engine)


# --- PYDANTIC SCHEMAS ---
class UserCreate(BaseModel):
  email: EmailStr
  password: str


class UserLogin(BaseModel):
  email: EmailStr
  password: str


class UserResponse(BaseModel):
  id: int
  email: str

  class Config:
    from_attributes = True


# --- FASTAPI APP ---
app = FastAPI(
    title="CatalogGuard AI API", description="SaaS Backend & Audit Engine"
)


# --- NATIVE BCRYPT SECURITY HELPERS ---
def hash_password(password: str) -> str:
  return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode(
      "utf-8"
  )


def verify_password(plain_password: str, hashed_password: str) -> bool:
  return bcrypt.checkpw(
      plain_password.encode("utf-8"), hashed_password.encode("utf-8")
  )


def get_db():
  db = SessionLocal()
  try:
    yield db
  finally:
    db.close()


# --- USER REGISTRATION ENDPOINT ---
@app.post(
    "/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED
)
def register_user(user: UserCreate, db: Session = Depends(get_db)):
  existing_user = db.query(User).filter(User.email == user.email).first()
  if existing_user:
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Email is already registered with CatalogGuard AI",
    )

  hashed_password = hash_password(user.password)
  new_user = User(email=user.email, hashed_password=hashed_password)
  db.add(new_user)
  db.commit()
  db.refresh(new_user)
  return new_user


# --- USER LOGIN ENDPOINT ---
@app.post("/login")
def login_user(user: UserLogin, db: Session = Depends(get_db)):
  db_user = db.query(User).filter(User.email == user.email).first()
  if not db_user or not verify_password(user.password, db_user.hashed_password):
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid email or password",
    )
  return {"message": "Login successful", "email": db_user.email}


# --- AI CATALOG AUDIT ENDPOINT ---
@app.post("/audit-catalog")
async def audit_catalog(
    store_file: UploadFile = File(...), supplier_file: UploadFile = File(...)
):
  try:
    store_contents = await store_file.read()
    supplier_contents = await supplier_file.read()

    store_catalogue = pd.read_csv(io.BytesIO(store_contents))
    supplier_catalogue = pd.read_csv(io.BytesIO(supplier_contents))

    for df in [store_catalogue, supplier_catalogue]:
      if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)
      if "Deatils" in df.columns:
        df.rename(columns={"Deatils": "Details"}, inplace=True)
      df.drop_duplicates(inplace=True)
      df.reset_index(drop=True, inplace=True)
      df["SellPrice"] = pd.to_numeric(
          df["SellPrice"].astype(str).str.replace(r"[^\d.]", "", regex=True),
          errors="coerce",
      )
      df["BrandName"] = df["BrandName"].astype(str).str.lower().str.strip()
      df["Category"] = df["Category"].astype(str).str.lower().str.strip()
      df["Details"] = df["Details"].astype(str).str.lower().str.strip()
      df["Product_Signature"] = (
          df["BrandName"] + "_" + df["Category"] + "_" + df["Details"].str[:30]
      )

    if "Product_ID" not in store_catalogue.columns:
      store_catalogue["Product_ID"] = [
          f"PROD_{i+1000}" for i in range(len(store_catalogue))
      ]
    if "Product_ID" not in supplier_catalogue.columns:
      supplier_catalogue["Product_ID"] = [
          f"PROD_{i+1000}" for i in range(len(supplier_catalogue))
      ]

    comparison_df = pd.merge(
        store_catalogue[
            ["Product_ID", "Product_Signature", "SellPrice", "BrandName"]
        ],
        supplier_catalogue[["Product_ID", "SellPrice"]],
        on="Product_ID",
        how="outer",
        suffixes=("_Store", "_Supplier"),
    )

    missing_in_supplier = comparison_df[
        comparison_df["SellPrice_Supplier"].isna()
    ]
    missing_in_store = comparison_df[comparison_df["SellPrice_Store"].isna()]
    price_mismatch = comparison_df[
        (comparison_df["SellPrice_Store"].notna())
        & (comparison_df["SellPrice_Supplier"].notna())
        & (
            comparison_df["SellPrice_Store"]
            != comparison_df["SellPrice_Supplier"]
        )
    ]

    # Build detailed discrepancy list for table display
    discrepancy_records = []
    for _, row in missing_in_supplier.iterrows():
      discrepancy_records.append({
          "Product_ID": row["Product_ID"],
          "Discrepancy_Type": "Missing in Supplier",
          "Store_Price": row["SellPrice_Store"],
          "Supplier_Price": None,
      })
    for _, row in missing_in_store.iterrows():
      discrepancy_records.append({
          "Product_ID": row["Product_ID"],
          "Discrepancy_Type": "Missing in Store",
          "Store_Price": None,
          "Supplier_Price": row["SellPrice_Supplier"],
      })
    for _, row in price_mismatch.iterrows():
      discrepancy_records.append({
          "Product_ID": row["Product_ID"],
          "Discrepancy_Type": "Price Mismatch",
          "Store_Price": row["SellPrice_Store"],
          "Supplier_Price": row["SellPrice_Supplier"],
      })

    total_evaluated = len(comparison_df)
    total_discrepancies = (
        len(missing_in_supplier)
        + len(missing_in_store)
        + len(price_mismatch)
    )
    consistency_rate = (
        max(0, (total_evaluated - total_discrepancies) / total_evaluated)
        * 100
        if total_evaluated > 0
        else 100
    )

    return {
        "status": "Success",
        "total_unique_evaluated": total_evaluated,
        "missing_in_supplier": len(missing_in_supplier),
        "missing_in_store": len(missing_in_store),
        "price_mismatches_detected": len(price_mismatch),
        "catalog_consistency_rate": round(consistency_rate, 2),
        "discrepancies": discrepancy_records,
    }

  except Exception as e:
    raise HTTPException(
        status_code=400, detail=f"Error processing files: {str(e)}"
    )