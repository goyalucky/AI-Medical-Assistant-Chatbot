import streamlit as st
from utils.api import upload_pdf_api

def render_uploader():
    st.sidebar.header("📤 Upload Medical Document PDFs")
    uploaded_files = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    if st.sidebar.button("Upload DB") and uploaded_files:
        response = upload_pdf_api(uploaded_files)
        if response.status_code == 200:
            st.sidebar.success("Files uploaded and processed successfully!")
        else:
            st.sidebar.error(f"Error: {response.text}")