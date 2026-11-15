import io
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
            st.success("Registration successful! You can now log in.")
          else:
            try:
              err_detail = response.json().get("detail", "Registration failed.")
            except Exception:
              err_detail = response.text
            st.error(f"Server Error ({response.status_code}): {err_detail}")
        except Exception as e:
          st.error(f"Could not connect to backend server ({e}).")
      else:
        st.warning("Please fill in both fields.")

  with tab2:
    st.write("Log in to your account.")
    log_email = st.text_input("Email Address", key="log_email_in")
    log_password = st.text_input(
        "Password", type="password", key="log_password_in"
    )

    if st.button("Login"):
      if log_email and log_password:
        try:
          response = requests.post(
              f"{API_URL}/login",
              json={"email": log_email, "password": log_password},
          )
          if response.status_code == 200:
            st.success(f"Welcome back, {log_email}! 🎉")
            st.session_state["logged_in"] = True
            st.session_state["user_email"] = log_email
          else:
            try:
              err_detail = response.json().get("detail", "Login failed.")
            except Exception:
              err_detail = response.text
            st.error(f"Login Failed ({response.status_code}): {err_detail}")
        except Exception as e:
          st.error(f"Could not connect to backend server ({e}).")
      else:
        st.warning("Please enter both email and password.")

# --- SECTION 2: AUDIT DASHBOARD ---
elif auth_mode == "Audit Dashboard":
  st.subheader("📊 Live Catalog Audit & Discrepancy Engine")
  st.write(
      "Upload your store catalog CSV and the supplier catalog CSV below to"
      " run an automated discrepancy audit."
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
          "Analyzing catalogs, normalizing keys, and running discrepancy"
          " algorithm..."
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
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Products Evaluated", result["total_unique_evaluated"])
            m2.metric(
                "Missing in Supplier",
                result["missing_in_supplier"],
                delta_color="inverse",
            )
            m3.metric(
                "Missing in Store",
                result["missing_in_store"],
                delta_color="inverse",
            )
            m4.metric(
                "Price Mismatches",
                result["price_mismatches_detected"],
                delta_color="inverse",
            )
            m5.metric(
                "Catalog Match Rate",
                f"{result['catalog_consistency_rate']}%",
            )

            # Detailed Discrepancies Table
            st.markdown("---")
            st.subheader("🔍 Detailed Discrepancy Report")
            discrepancies = result.get("discrepancies", [])

            if discrepancies:
              disc_df = pd.DataFrame(discrepancies)
              st.dataframe(disc_df, use_container_width=True)

              # Download CSV Report Feature
              csv_data = disc_df.to_csv(index=False).encode("utf-8")
              st.download_button(
                  label="📥 Download Discrepancy Report (CSV)",
                  data=csv_data,
                  file_name="catalog_discrepancy_report.csv",
                  mime="text/csv",
              )
            else:
              st.success(
                  "No discrepancies detected! Both catalogs match perfectly."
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