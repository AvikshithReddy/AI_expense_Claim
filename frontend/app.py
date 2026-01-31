"""
Streamlit frontend for AI Expense Claim Processing system
"""
import streamlit as st
import requests
from urllib.parse import urlparse, urlunparse
import pandas as pd
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import os
from PIL import Image
import io

# Try to import pdf2image for PDF support
try:
    from pdf2image import convert_from_bytes
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# Page configuration
st.set_page_config(
    page_title="AI Expense Claim Processor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api")


def _with_localhost_fallback(url: str) -> str:
    """
    If URL host is 'api' (docker service name) and fails, switch to localhost.
    """
    parsed = urlparse(url)
    if parsed.hostname == "api":
        return urlunparse(parsed._replace(netloc=f"localhost:{parsed.port or 8000}"))
    return url


def _post_with_fallback(url: str, **kwargs):
    try:
        return requests.post(url, **kwargs)
    except requests.exceptions.RequestException:
        fallback = _with_localhost_fallback(url)
        if fallback != url:
            return requests.post(fallback, **kwargs)
        raise


def _get_with_fallback(url: str, **kwargs):
    try:
        return requests.get(url, **kwargs)
    except requests.exceptions.RequestException:
        fallback = _with_localhost_fallback(url)
        if fallback != url:
            return requests.get(fallback, **kwargs)
        raise

# Styling
st.markdown("""
<style>
    .header-title {
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success {
        color: #09ab3b;
    }
    .error {
        color: #ff2b2b;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.markdown("# 📋 Navigation")
page = st.sidebar.radio(
    "Select a page:",
    [
        "📤 Upload Receipt",
        "📊 View Expenses",
        "📈 Analytics",
        "🏪 Vendor Analysis",
        "📁 Categories"
    ]
)

# Helper functions
def fetch_expenses(skip=0, limit=100, start_date=None, end_date=None, category=None, vendor=None):
    """Fetch expenses from API"""
    try:
        params = {
            "skip": skip,
            "limit": limit
        }
        if start_date:
            params["start_date"] = start_date.isoformat()
        if end_date:
            params["end_date"] = end_date.isoformat()
        if category:
            params["category"] = category
        if vendor:
            params["vendor"] = vendor
        
        response = _get_with_fallback(f"{API_BASE_URL}/expenses", params=params)
        response.raise_for_status()
        return response.json(), None
    except Exception as e:
        return None, f"Error fetching expenses: {str(e)}"


def fetch_monthly_summary(year, month):
    """Fetch monthly summary"""
    try:
        response = _get_with_fallback(f"{API_BASE_URL}/analytics/monthly", params={"months": 12})
        response.raise_for_status()
        return response.json(), None  # returns list of month summaries
    except Exception as e:
        return None, f"Error fetching monthly summary: {str(e)}"


def fetch_category_stats():
    """Fetch category statistics"""
    try:
        response = _get_with_fallback(f"{API_BASE_URL}/analytics/by-category")
        response.raise_for_status()
        return response.json(), None  # list of dicts
    except Exception as e:
        return None, f"Error fetching category stats: {str(e)}"


def fetch_overall_analytics():
    """Fetch overall analytics"""
    try:
        response = _get_with_fallback(f"{API_BASE_URL}/analytics/summary")
        response.raise_for_status()
        payload = response.json()
        summary = payload.get("summary", {})
        return {
            "total_expenses": summary.get("count", 0),
            "total_amount": summary.get("total", 0.0),
            "average_expense": summary.get("avg", 0.0),
            "currency": "USD",
            "by_category": payload.get("by_category", []),
            "date_range": payload.get("date_range", {})
        }, None
    except Exception as e:
        return None, f"Error fetching overall analytics: {str(e)}"


# Page 1: Upload Receipt
if page == "📤 Upload Receipt":
    st.markdown('<p class="header-title">📤 Upload Receipt & Extract Data</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        This AI-powered system will:
        1. 📸 Process your receipt image
        2. 🔍 Extract text using OCR
        3. 🤖 Identify vendor, amount, date, and category
        4. ✅ Validate and normalize the data
        5. 💾 Save to your expense database
        """)
    
    uploaded_file = st.file_uploader(
        "Choose a receipt image",
        type=["jpg", "jpeg", "png", "pdf"],
        help="Upload a clear image of your receipt or bill"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Handle PDF files
            if uploaded_file.type == "application/pdf":
                if PDF_SUPPORT:
                    try:
                        pdf_bytes = uploaded_file.read()
                        images = convert_from_bytes(pdf_bytes)
                        if images:
                            st.image(images[0], caption="Uploaded Receipt (PDF - First Page)", use_column_width=True)
                            st.info("ℹ️ Using first page of PDF for processing")
                    except Exception as e:
                        st.error(f"Error converting PDF: {e}")
                        st.info("💡 Tip: Try converting the PDF to an image (JPG/PNG) first using an online tool")
                else:
                    st.warning("⚠️ PDF support not available. Install pdf2image: `pip install pdf2image`")
                    st.info("For now, please convert your PDF to an image (JPG/PNG) using an online tool like smallpdf.com")
            else:
                # Display image files
                try:
                    st.image(uploaded_file, caption="Uploaded Receipt", use_column_width=True)
                except Exception as e:
                    st.error(f"Error displaying image: {e}")
        
        with col2:
            if st.button("🚀 Process Receipt", use_container_width=True, type="primary"):
                with st.spinner("Processing receipt..."):
                    try:
                        files = {"file": uploaded_file}
                        upload_response = _post_with_fallback(f"{API_BASE_URL}/upload", files=files)
                        upload_response.raise_for_status()
                        upload_result = upload_response.json()

                        if not upload_result.get("success"):
                            raise ValueError(upload_result.get("error") or "Upload failed")

                        job_id = upload_result["job_id"]

                        # Trigger processing immediately for now
                        process_response = _post_with_fallback(f"{API_BASE_URL}/process/{job_id}")
                        process_response.raise_for_status()
                        result = process_response.json()
                        
                        if result.get("success"):
                            st.success("✅ Receipt processed successfully!")
                            
                            # Display extracted data
                            with st.expander("📋 Extracted Data", expanded=True):
                                data = result.get("data", {})
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Vendor", data.get("vendor_name", "N/A"))
                                    amount_val = data.get("amount")
                                    st.metric("Amount", f"{float(amount_val):.2f} {data.get('currency', 'USD')}" if amount_val else "N/A")
                                
                                with col2:
                                    txn_date = data.get("transaction_date", "N/A")
                                    st.metric("Date", txn_date[:10] if isinstance(txn_date, str) else str(txn_date))
                                    st.metric("Category", data.get("vendor_category", "N/A"))
                            
                            # Display quality metrics
                            with st.expander("📊 Quality Metrics"):
                                metrics = result.get("validation", {})
                                qa_warnings = result.get("qa_warnings", [])
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Valid", "✅ Yes" if metrics.get("is_valid") else "❌ No")
                                with col2:
                                    completeness = metrics.get("completeness_percentage", 0)
                                    st.metric("Completeness", f"{completeness:.1f}%" if completeness else "N/A")
                                with col3:
                                    st.metric("Status", result.get("qa_status", "N/A"))
                                
                                if qa_warnings:
                                    st.warning(" | ".join(qa_warnings))
                            
                            # Display processing times
                            with st.expander("⏱️ Processing Times"):
                                times = result.get("processing_times", {})
                                if times:
                                    processing_df = pd.DataFrame({
                                        "Step": list(times.keys()),
                                        "Time (seconds)": list(times.values())
                                    })
                                    st.dataframe(processing_df, use_container_width=True)
                                else:
                                    st.info("Timing data not available.")
                        else:
                            error_msg = result.get('error') or result.get('database_error') or 'Unknown error'
                            st.error(f"❌ Processing failed: {error_msg}")
                            
                            # Show debugging info
                            with st.expander("🔍 Debug Info"):
                                st.json({
                                    'success': result.get('success'),
                                    'error': result.get('error'),
                                    'database_error': result.get('database_error'),
                                    'data': result.get('data'),
                                    'quality_metrics': result.get('quality_metrics')
                                })
                    
                    except Exception as e:
                        st.error(f"❌ Error uploading file: {str(e)}")
                        import traceback
                        with st.expander("🔍 Error Traceback"):
                            st.code(traceback.format_exc())


# Page 2: View Expenses
elif page == "📊 View Expenses":
    st.markdown('<p class="header-title">📊 View Your Expenses</p>', unsafe_allow_html=True)
    
    # Filters
    st.markdown("### Filters")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=30))
    
    with col2:
        end_date = st.date_input("End Date", value=datetime.now())
    
    with col3:
        category = st.selectbox(
            "Category",
            ["All", "Food & Dining", "Travel", "Accommodation", "Transportation", "Entertainment", "Shopping", "Other"]
        )
        category = None if category == "All" else category
    
    with col4:
        vendor = st.text_input("Vendor (partial match)")
    
    # Fetch and display expenses
    if st.button("🔍 Search", use_container_width=True, type="primary"):
        expenses, error = fetch_expenses(
            start_date=datetime.combine(start_date, datetime.min.time()),
            end_date=datetime.combine(end_date, datetime.max.time()),
            category=category,
            vendor=vendor if vendor else None
        )
        
        if error:
            st.error(error)
        elif expenses:
            df = pd.DataFrame(expenses)
            df["transaction_date"] = pd.to_datetime(df["transaction_date"]).dt.date
            
            st.markdown(f"### Found {len(df)} expenses")
            st.dataframe(df, use_container_width=True)
            
            # Summary statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Expenses", len(df))
            with col2:
                st.metric("Total Amount", f"${df['amount'].sum():.2f}")
            with col3:
                st.metric("Average", f"${df['amount'].mean():.2f}")
            with col4:
                st.metric("Max", f"${df['amount'].max():.2f}")
        else:
            st.info("No expenses found. Try uploading some receipts!")


# Page 3: Analytics
elif page == "📈 Analytics":
    st.markdown('<p class="header-title">📈 Expense Analytics</p>', unsafe_allow_html=True)
    
    # Overall analytics
    analytics, error = fetch_overall_analytics()
    
    if error:
        st.error(error)
    elif analytics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Expenses", analytics["total_expenses"])
        
        with col2:
            st.metric("Total Spent", f"${analytics['total_amount']:.2f}")
        
        with col3:
            st.metric("Average", f"${analytics['average_expense']:.2f}")
        
        with col4:
            st.metric("Currency", analytics["currency"])
    
    # Monthly selector
    st.markdown("### Monthly Breakdown")
    monthly_summary, error = fetch_monthly_summary(datetime.now().year, datetime.now().month)
    
    if error:
        st.error(error)
    elif monthly_summary:
        df = pd.DataFrame(monthly_summary)
        df.rename(columns={"month": "Month", "total": "Total", "count": "Count", "avg": "Average"}, inplace=True)
        st.dataframe(df, use_container_width=True)
        if not df.empty:
            fig = px.bar(df, x="Month", y="Total", title="Monthly Spending")
            st.plotly_chart(fig, use_container_width=True)


# Page 4: Vendor Analysis
elif page == "🏪 Vendor Analysis":
    st.markdown('<p class="header-title">🏪 Vendor Analysis</p>', unsafe_allow_html=True)
    
    vendor_name = st.text_input("Enter Vendor Name", placeholder="e.g., Starbucks")
    
    if vendor_name and st.button("🔍 Search Vendor", use_container_width=True, type="primary"):
        try:
            response = _get_with_fallback(f"{API_BASE_URL}/analytics/by-merchant")
            response.raise_for_status()
            all_merchants = response.json()

            # Find the specific vendor stats
            vendor_stats = None
            for merchant in all_merchants:
                if merchant.get('merchant', '').lower() == vendor_name.lower():
                    vendor_stats = merchant
                    break

            if vendor_stats:
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Spent", f"${vendor_stats.get('total', 0):.2f}")

                with col2:
                    st.metric("Visits", vendor_stats.get("count", 0))

                with col3:
                    st.metric("Average", f"${vendor_stats.get('avg', 0):.2f}")
            
                with col4:
                    st.metric("Currency", "USD")
            
            st.markdown("#### Transaction History")
            st.info("Historical per-vendor breakdown not available in API yet.")
        
        except Exception as e:
            st.error(f"Vendor not found or error occurred: {str(e)}")


# Page 5: Categories
elif page == "📁 Categories":
    st.markdown('<p class="header-title">📁 Category Analysis</p>', unsafe_allow_html=True)
    
    if st.button("📊 Load Category Stats", use_container_width=True, type="primary"):
        with st.spinner("Loading statistics..."):
            category_stats, error = fetch_category_stats()
            
            if error:
                st.error(error)
            elif category_stats:
                df = pd.DataFrame(category_stats)
                df.rename(columns={"category": "Category", "total": "Total", "count": "Count", "pct": "Percentage"}, inplace=True)
                st.dataframe(df, use_container_width=True)
                
                if not df.empty:
                    fig = px.bar(
                        df,
                        x="Category",
                        y="Total",
                        title="Total Spending by Category",
                        color_discrete_sequence=px.colors.qualitative.Set3
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No categories found. Upload receipts to get started!")

# Footer
st.markdown("---")
st.markdown("""
<p style="text-align: center; color: #808080;">
    🤖 AI-Powered Expense Claim Processing System | v1.0 | 
    Built with FastAPI, Streamlit, and Machine Learning
</p>
""", unsafe_allow_html=True)
