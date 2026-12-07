import io
import bcrypt
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, EmailStr
from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.sql import func

from matcher import score_candidate_pairs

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
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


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


def _normalize_catalog(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)
    if "Deatils" in df.columns and "Details" not in df.columns:
        df.rename(columns={"Deatils": "Details"}, inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    if "SellPrice" in df.columns:
        df["SellPrice"] = pd.to_numeric(
            df["SellPrice"].astype(str).str.replace(r"[^\d.]", "", regex=True),
            errors="coerce",
        )
    else:
        df["SellPrice"] = 0.0

    for col in ("MRP", "StockQuantity"):
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(r"[^\d.]", "", regex=True),
                errors="coerce",
            ).fillna(0)
        else:
            df[col] = 0

    for col, default in [
        ("BrandName", ""),
        ("Category", ""),
        ("Details", ""),
        ("Product_Name", ""),
    ]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].astype(str).str.strip()

    if not df["Product_Name"].replace("", pd.NA).notna().any() and df["Details"].str.len().gt(0).any():
        df["Product_Name"] = df["Details"].str[:60]

    if "Product_ID" not in df.columns:
        df["Product_ID"] = [f"{prefix}_{i+1000}" for i in range(len(df))]
    df["Product_ID"] = df["Product_ID"].astype(str).str.strip()

    df["Product_Signature"] = (
        df["BrandName"].str.lower()
        + "_"
        + df["Category"].str.lower()
        + "_"
        + df["Details"].str.lower().str[:30]
    )
    return df


# --- AI CATALOG AUDIT ENDPOINT ---
@app.post("/audit-catalog")
async def audit_catalog(
    store_file: UploadFile = File(...),
    supplier_file: UploadFile = File(...),
    model_mode: str = Form("hybrid"),
):
    try:
        store_contents = await store_file.read()
        supplier_contents = await supplier_file.read()

        store_catalogue = _normalize_catalog(
            pd.read_csv(io.BytesIO(store_contents)), "STORE"
        )
        supplier_catalogue = _normalize_catalog(
            pd.read_csv(io.BytesIO(supplier_contents)), "SUPP"
        )

        comparison_df = pd.merge(
            store_catalogue[
                [
                    "Product_ID",
                    "Product_Name",
                    "Product_Signature",
                    "SellPrice",
                    "MRP",
                    "StockQuantity",
                    "BrandName",
                    "Category",
                ]
            ],
            supplier_catalogue[
                [
                    "Product_ID",
                    "Product_Name",
                    "SellPrice",
                    "MRP",
                    "StockQuantity",
                    "BrandName",
                    "Category",
                ]
            ],
            on="Product_ID",
            how="outer",
            suffixes=("_store", "_supplier"),
        )

        # Prepare pair dataframe for multi-model scoring
        pairs_for_scoring = pd.DataFrame({
            "Product_ID_store": comparison_df["Product_ID"].fillna(""),
            "Product_ID_supplier": comparison_df["Product_ID"].fillna(""),
            "Product_Name_store": comparison_df["Product_Name_store"].fillna(""),
            "Product_Name_supplier": comparison_df["Product_Name_supplier"].fillna(""),
            "BrandName_store": comparison_df["BrandName_store"].fillna(""),
            "BrandName_supplier": comparison_df["BrandName_supplier"].fillna(""),
            "Category_store": comparison_df["Category_store"].fillna(""),
            "Category_supplier": comparison_df["Category_supplier"].fillna(""),
            "MRP_store": comparison_df["MRP_store"].fillna(0),
            "MRP_supplier": comparison_df["MRP_supplier"].fillna(0),
            "SellPrice_store": comparison_df["SellPrice_store"].fillna(0),
            "SellPrice_supplier": comparison_df["SellPrice_supplier"].fillna(0),
            "StockQuantity_store": comparison_df["StockQuantity_store"].fillna(0),
            "StockQuantity_supplier": comparison_df["StockQuantity_supplier"].fillna(0),
        })

        scoring = score_candidate_pairs(pairs_for_scoring, model_mode=model_mode)
        comparison_df["match_score"] = scoring["scores"]

        missing_in_supplier = comparison_df[comparison_df["SellPrice_supplier"].isna()]
        missing_in_store = comparison_df[comparison_df["SellPrice_store"].isna()]
        price_mismatch = comparison_df[
            (comparison_df["SellPrice_store"].notna())
            & (comparison_df["SellPrice_supplier"].notna())
            & (comparison_df["SellPrice_store"] != comparison_df["SellPrice_supplier"])
        ]

        discrepancy_records = []
        for _, row in missing_in_supplier.iterrows():
            discrepancy_records.append({
                "Product_ID": row["Product_ID"],
                "Discrepancy_Type": "Missing in Supplier",
                "Store_Price": None if pd.isna(row["SellPrice_store"]) else float(row["SellPrice_store"]),
                "Supplier_Price": None,
                "Match_Score": float(row["match_score"]),
            })
        for _, row in missing_in_store.iterrows():
            discrepancy_records.append({
                "Product_ID": row["Product_ID"],
                "Discrepancy_Type": "Missing in Store",
                "Store_Price": None,
                "Supplier_Price": None if pd.isna(row["SellPrice_supplier"]) else float(row["SellPrice_supplier"]),
                "Match_Score": float(row["match_score"]),
            })
        for _, row in price_mismatch.iterrows():
            discrepancy_records.append({
                "Product_ID": row["Product_ID"],
                "Discrepancy_Type": "Price Mismatch",
                "Store_Price": float(row["SellPrice_store"]),
                "Supplier_Price": float(row["SellPrice_supplier"]),
                "Match_Score": float(row["match_score"]),
            })

        total_evaluated = len(comparison_df)
        total_discrepancies = (
            len(missing_in_supplier)
            + len(missing_in_store)
            + len(price_mismatch)
        )
        consistency_rate = (
            max(0.0, (total_evaluated - total_discrepancies) / total_evaluated) * 100
            if total_evaluated > 0
            else 100.0
        )

        return {
            "status": "Success",
            "model_used": model_mode,
            "total_unique_evaluated": total_evaluated,
            "missing_in_supplier": len(missing_in_supplier),
            "missing_in_store": len(missing_in_store),
            "price_mismatches_detected": len(price_mismatch),
            "catalog_consistency_rate": round(consistency_rate, 2),
            "model_summary": scoring["model_summary"],
            "discrepancies": discrepancy_records,
        }

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error processing files: {str(e)}"
        )