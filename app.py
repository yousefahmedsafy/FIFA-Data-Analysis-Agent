# -*- coding: utf-8 -*-
import streamlit as st
from core.logging import setup_logging, get_log_display_html

# Initialize logging
logger = setup_logging()

st.set_page_config(
    page_title="FIFA Data Analysis Agent",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import screens
from screens.chat_screen import render_chat_screen
from screens.dashboard_screen import render_dashboard_screen

def main():
    # Create navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Chat Analysis", "Dashboard"],
        index=0
    )
    
    if page == "Chat Analysis":
        render_chat_screen()
    elif page == "Dashboard":
        render_dashboard_screen()
    
    # Log viewer (collapsible)
    with st.sidebar:
        st.divider()
        with st.expander("Logs", expanded=False):
            st.caption("Application activity log")
            log_html = get_log_display_html()
            st.markdown(log_html, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
