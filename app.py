import pandas as pd
import requests
import streamlit as st

# Configure page settings
st.set_page_config(
    page_title="CatalogGuard AI", page_icon="🛡️", layout="wide"
)

# Backend API URL
API_URL = "http://127.0.0.1:8000"

st.title("🛡️ CatalogGuard AI")
st.markdown(
    "### Enterprise E-Commerce Catalog Audit & Discrepancy Detection SaaS"
)
st.write(
    "Securely match inventories, detect supplier price hikes, and flag missing"
    " stock in seconds."
)

# Sidebar Navigation
auth_mode = st.sidebar.selectbox("Choose Action", ["Login / Register", "Audit Dashboard"])

# --- SECTION 1: AUTHENTICATION ---
if auth_mode == "Login / Register":
  st.subheader("🔐 User Authentication")

  tab1, tab2 = st.tabs(["Register Account", "Login"])

  with tab1:
    st.write("Create a new CatalogGuard AI account.")
    reg_email = st.text_input("Email Address", key="reg_email")
    reg_password = st.text_input(
        "Password", type="password", key="reg_password"
    )

    if st.button("Register Now"):
      if reg_email and reg_password:
        try:
          response = requests.post(
              f"{API_URL}/register",
              json={"email": reg_email, "password": reg_password},
          )
          if response.status_code == 201:
            st.success(
                "Registration successful! You can now log in or proceed to"
                " audit."
            )
          else:
            # Safe error handling for non-JSON responses
            try:
              err_detail = response.json().get("detail", "Registration failed.")
            except Exception:
              err_detail = response.text
            st.error(f"Server Error ({response.status_code}): {err_detail}")
        except Exception as e:
          st.error(
              f"Could not connect to backend server. Make sure FastAPI is running"
              f" ({e})."
          )
      else:
        st.warning("Please fill in both fields.")

  with tab2:
    st.write("Log in to your account.")
    log_email = st.text_input("Email Address", key="log_email")
    log_password = st.text_input("Password", type="password", key="log_password")
    if st.button("Login"):
      if log_email:
        st.success(f"Welcome back, {log_email}!")
      else:
        st.warning("Please enter your email.")

# --- SECTION 2: AUDIT DASHBOARD ---
elif auth_mode == "Audit Dashboard":
  st.subheader("📊 Live Catalog Audit & Discrepancy Engine")
  st.write(
      "Upload your store catalog CSV and the supplier catalog CSV below to"
      " run an automated audit."
  )

  col1, col2 = st.columns(2)

  with col1:
    st.markdown("#### 🏪 Store Catalogue")
    store_file = st.file_uploader(
        "Upload Store CSV", type=["csv"], key="store"
    )

  with col2:
    st.markdown("#### 📦 Supplier Catalogue")
    supplier_file = st.file_uploader(
        "Upload Supplier CSV", type=["csv"], key="supplier"
    )

  if st.button("Run AI Audit", type="primary"):
    if store_file and supplier_file:
      with st.spinner(
          "Analyzing catalogs and running discrepancy detection algorithm..."
      ):
        try:
          files = {
              "store_file": (
                  store_file.name,
                  store_file.getvalue(),
                  "text/csv",
              ),
              "supplier_file": (
                  supplier_file.name,
                  supplier_file.getvalue(),
                  "text/csv",
              ),
          }
          response = requests.post(f"{API_URL}/audit-catalog", files=files)

          if response.status_code == 200:
            result = response.json()
            st.balloons()
            st.success("Audit Completed Successfully! 🎉")

            # Display metrics cards
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Total Products Audited",
                result["total_products_audited"],
            )
            m2.metric(
                "Missing in Supplier",
                result["missing_in_supplier"],
                delta_color="inverse",
            )
            m3.metric(
                "Price Mismatches",
                result["price_mismatches_detected"],
                delta_color="inverse",
            )
            m4.metric(
                "Catalog Accuracy Match",
                f"{result['catalog_accuracy_match_percentage']}%",
            )
          else:
            try:
              err_detail = response.json().get("detail", "Audit failed.")
            except Exception:
              err_detail = response.text
            st.error(f"Server Error ({response.status_code}): {err_detail}")
        except Exception as e:
          st.error(
              f"Error connecting to backend server: {e}. Is Uvicorn running?"
          )
    else:
      st.warning("Please upload both CSV files before running the audit.")