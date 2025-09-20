import streamlit as st

def render_history_download():
    if st.session_state.get("messages"):
        chat_text = "\n\n".join(
            [f"{m['role'].upper()}: {str(m.get('content', ''))}" for m in st.session_state.messages]
        )
        st.download_button(
            "Download Chat History",
            chat_text,
            file_name="chat_history.txt",
            mime="text/plain"
        )
