import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="CatalogGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_api_url() -> str:
    try:
        if "API_URL" in st.secrets and st.secrets["API_URL"]:
            return str(st.secrets["API_URL"]).rstrip("/")
    except Exception:
        pass
    return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


API_URL = get_api_url()
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "frontend" else HERE
DATA_DIR = PROJECT_ROOT / "data"

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #eef2ff 0%, #f8fafc 50%, #ecfeff 100%);
            color: #0f172a;
        }
        .stApp p, .stApp label, .stApp span, .stApp li, .stMarkdown {
            color: #0f172a;
        }
        [data-testid="stSidebar"] {
            background: #111827;
        }
        [data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #ffffff !important;
            border: 1.5px dashed #6366f1 !important;
            border-radius: 12px !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #1e293b !important;
        }
        .hero-banner {
            background: linear-gradient(120deg, #1e1b4b 0%, #3730a3 55%, #0284c7 100%);
            padding: 1.5rem 2rem;
            border-radius: 16px;
            box-shadow: 0 12px 26px -8px rgba(30, 27, 75, 0.35);
            margin-bottom: 1.2rem;
        }
        .hero-banner h1, .hero-banner p, .hero-badge {
            color: #ffffff !important;
        }
        .hero-banner h1 {
            margin: 0.25rem 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 800;
        }
        .hero-banner p {
            margin: 0;
            opacity: 0.92;
            font-size: 1rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .kpi-card {
            background: #ffffff;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            border: 1px solid #e2e8f0;
            border-top: 4px solid var(--accent, #4f46e5);
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b !important;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a !important;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #475569 !important;
            margin-top: 0.25rem;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #4f46e5 0%, #0284c7 100%);
            color: #ffffff !important;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 1.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in {
    "logged_in": False,
    "user_email": "",
    "nav_mode": "Login / Register",
    "go_to_dashboard": False,
    "last_audit_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state["go_to_dashboard"]:
    st.session_state["nav_mode"] = "Audit Dashboard"
    st.session_state["go_to_dashboard"] = False

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">ML • DEEP LEARNING • TRANSFORMER AUDIT ENGINE</div>
        <h1>🛡️ CatalogGuard AI</h1>
        <p>Enterprise E-Commerce Catalog Audit, Product Matching &amp; Discrepancy Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🧭 Navigation")
    auth_mode = st.selectbox(
        "Choose Action",
        ["Login / Register", "Audit Dashboard"],
        key="nav_mode",
    )
    st.markdown("---")
    st.markdown("**Active AI Stack**")
    st.caption("🌲 Random Forest • 🧠 Siamese NN • 🤗 Sentence-BERT")

    if st.session_state["logged_in"]:
        st.markdown("---")
        st.success(f"Signed in:\n{st.session_state['user_email']}")
        if st.button("Logout", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["user_email"] = ""
            st.session_state["last_audit_result"] = None
            st.session_state["nav_mode"] = "Login / Register"
            st.rerun()


def render_kpi_card(label: str, value: str, subtext: str, accent_hex: str) -> str:
    return (
        f'<div class="kpi-card" style="--accent: {accent_hex};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def execute_audit(
    store_name: str,
    store_bytes: bytes,
    supp_name: str,
    supp_bytes: bytes,
    mode: str,
):
    with st.spinner(f"Running '{mode}' matching & discrepancy audit..."):
        response = requests.post(
            f"{API_URL}/audit-catalog",
            data={"model_mode": mode},
            files={
                "store_file": (store_name, store_bytes, "text/csv"),
                "supplier_file": (supp_name, supp_bytes, "text/csv"),
            },
            timeout=120,
        )
    if response.status_code == 200:
        st.session_state["last_audit_result"] = response.json()
        st.success(f"Audit Completed! Active Mode: `{mode}`")
    else:
        try:
            err_detail = response.json().get("detail", "Audit failed.")
        except Exception:
            err_detail = response.text
        st.error(f"Server Error ({response.status_code}): {err_detail}")


if auth_mode == "Login / Register":
    st.subheader("🔐 Operator Access & Workspace Authentication")
    tab1, tab2 = st.tabs(["✨ Register Account", "🚀 Sign In"])

    with tab1:
        reg_email = st.text_input("Email Address", key="reg_email")
        reg_password = st.text_input(
            "Password", type="password", key="reg_password"
        )
        if st.button("Register Now", type="primary"):
            if reg_email and reg_password:
                try:
                    response = requests.post(
                        f"{API_URL}/register",
                        json={"email": reg_email, "password": reg_password},
                        timeout=30,
                    )
                    if response.status_code == 201:
                        st.success("Registration successful! Switch to Sign In.")
                    else:
                        st.error(
                            response.json().get("detail", "Registration failed.")
                        )
                except Exception as e:
                    st.error(f"Could not connect to backend server ({e}).")
            else:
                st.warning("Please fill in both email and password.")

    with tab2:
        log_email = st.text_input("Email Address", key="log_email_in")
        log_password = st.text_input(
            "Password", type="password", key="log_password_in"
        )
        if st.button("Login", type="primary"):
            if log_email and log_password:
                try:
                    response = requests.post(
                        f"{API_URL}/login",
                        json={"email": log_email, "password": log_password},
                        timeout=30,
                    )
                    if response.status_code == 200:
                        st.session_state["logged_in"] = True
                        st.session_state["user_email"] = log_email
                        st.session_state["go_to_dashboard"] = True
                        st.rerun()
                    else:
                        st.error(response.json().get("detail", "Login failed."))
                except Exception as e:
                    st.error(f"Could not connect to backend server ({e}).")
            else:
                st.warning("Please enter both email and password.")

elif auth_mode == "Audit Dashboard":
    st.subheader("📊 Live Catalog Audit & Multi-Model Discrepancy Engine")

    model_mode = st.selectbox(
        "🤖 Matching Engine / Model Mode",
        ["hybrid", "random_forest", "siamese_nn", "sentence_bert"],
        index=0,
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

    btn_col1, btn_col2 = st.columns([1, 1.3])
    with btn_col1:
        run_clicked = st.button(
            "Run AI Audit", type="primary", use_container_width=True
        )
    with btn_col2:
        sample_clicked = st.button(
            "⚡ Audit Project Sample CSVs", use_container_width=True
        )

    if run_clicked:
        if store_file and supplier_file:
            try:
                execute_audit(
                    store_file.name,
                    store_file.getvalue(),
                    supplier_file.name,
                    supplier_file.getvalue(),
                    model_mode,
                )
            except Exception as e:
                st.error(f"Error connecting to backend server: {e}")
        else:
            st.warning(
                "Please upload both CSV files or click 'Audit Project Sample"
                " CSVs'."
            )

    if sample_clicked:
        s_path = DATA_DIR / "CatalogGuard_Store_Catalog.csv"
        p_path = DATA_DIR / "CatalogGuard_Supplier_Catalog.csv"
        if s_path.exists() and p_path.exists():
            try:
                execute_audit(
                    s_path.name,
                    s_path.read_bytes(),
                    p_path.name,
                    p_path.read_bytes(),
                    model_mode,
                )
            except Exception as e:
                st.error(f"Error connecting to backend server: {e}")
        else:
            st.error("Sample CSV files not found in data/ folder.")

    result = st.session_state.get("last_audit_result")
    if result:
        st.markdown("---")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(
                render_kpi_card(
                    "Products Evaluated",
                    str(result["total_unique_evaluated"]),
                    f"Mode: {result.get('model_used', model_mode)}",
                    "#4f46e5",
                ),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                render_kpi_card(
                    "Missing in Supplier",
                    str(result["missing_in_supplier"]),
                    "Store-only SKUs",
                    "#f59e0b",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                render_kpi_card(
                    "Missing in Store",
                    str(result["missing_in_store"]),
                    "Supplier-only SKUs",
                    "#0284c7",
                ),
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                render_kpi_card(
                    "Price Mismatches",
                    str(result["price_mismatches_detected"]),
                    "Sell price variances",
                    "#e11d48",
                ),
                unsafe_allow_html=True,
            )
        with c5:
            st.markdown(
                render_kpi_card(
                    "Catalog Match Rate",
                    f"{result['catalog_consistency_rate']}%",
                    "Overall alignment",
                    "#10b981",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.subheader("🔍 Detailed Discrepancy Report")
        discrepancies = result.get("discrepancies", [])
        if discrepancies:
            disc_df = pd.DataFrame(discrepancies)
            options = ["All"]
            if "Discrepancy_Type" in disc_df.columns:
                options += sorted(
                    disc_df["Discrepancy_Type"].dropna().unique().tolist()
                )
            selected_type = st.selectbox(
                "Filter by Discrepancy Type", options, key="disc_type_filter"
            )
            filtered_df = (
                disc_df
                if selected_type == "All"
                else disc_df[disc_df["Discrepancy_Type"] == selected_type]
            )
            st.dataframe(
                filtered_df, use_container_width=True, hide_index=True
            )
            st.download_button(
                label="📥 Download Filtered Discrepancy Report (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="catalog_discrepancy_report.csv",
                mime="text/csv",
            )
        else:
            st.success(
                "No discrepancies detected! Both catalogs match perfectly."
            )

        model_summary = result.get("model_summary", [])
        if model_summary:
            st.markdown("---")
            st.subheader("📈 Model Accuracy & Performance Graphs")
            bench_df = pd.DataFrame(model_summary)
            st.dataframe(bench_df, use_container_width=True, hide_index=True)

            g1, g2, g3 = st.columns(3)
            with g1:
                if {"Model", "Accuracy"}.issubset(bench_df.columns):
                    acc_chart_df = bench_df.set_index("Model")[["Accuracy"]].copy()
                    acc_chart_df["Accuracy (%)"] = acc_chart_df["Accuracy"] * 100
                    st.markdown("**🎯 Model Accuracy (%)**")
                    st.bar_chart(acc_chart_df[["Accuracy (%)"]], height=240)
            with g2:
                if {"Model", "Accuracy", "F1"}.issubset(bench_df.columns):
                    st.markdown("**⚖️ Accuracy vs. F1 Score**")
                    st.bar_chart(
                        bench_df.set_index("Model")[["Accuracy", "F1"]],
                        height=240,
                    )
            with g3:
                if {"Model", "Runtime (s)"}.issubset(bench_df.columns):
                    st.markdown("**⚡ Inference Runtime (seconds)**")
                    st.bar_chart(
                        bench_df.set_index("Model")[["Runtime (s)"]],
                        height=240,
                    )