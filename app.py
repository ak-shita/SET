import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
from dotenv import load_dotenv

# Import directly from agents.py in the same folder
from src.agents import NexGapOrchestrator

# Load the hidden API key from the .env file (if it exists)
load_dotenv()

st.set_page_config(page_title="NEXGAP", layout="wide")

# --- Initialize Session State ---
if 'role' not in st.session_state:
    st.session_state.role = None
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
    st.session_state.data = None

# --- 1. LOGIN SCREEN ---
if st.session_state.role is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.title("NEXGAP Login")
        st.markdown("Authenticate to access the system.")
        
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                # Role-Based Authentication Logic
                if username == "researcher" and password == "user123":
                    st.session_state.role = "researcher"
                    st.rerun()
                elif username == "admin" and password == "dev123":
                    st.session_state.role = "developer"
                    st.rerun()
                else:
                    st.error("Invalid credentials. Access Denied.")

# --- 2. MAIN SECURE APPLICATION ---
else:
    # Get the API key from environment, but don't crash if it's missing 
    # so the Mock LLM bypass will still work.
    api_key = os.getenv("GEMINI_API_KEY")

    # --- SIDEBAR & CONTROLS ---
    with st.sidebar:
        st.title("System Controls")
        
        # Display the current logged-in role
        st.info(f"Logged in as: **{st.session_state.role.title()}**")
        
        if st.button("Logout", use_container_width=True):
            st.session_state.role = None
            st.session_state.analysis_complete = False
            st.session_state.data = None
            st.rerun()
            
        st.markdown("---")
        
        uploaded_files = st.file_uploader("Upload Research PDFs", accept_multiple_files=True, type=['pdf'])
        
        st.markdown("---")
        
        if st.button("Run Analysis", type="primary", use_container_width=True):
            if not uploaded_files or len(uploaded_files) < 2:
                st.error("Please upload at least 2 papers for cross-comparison.")
            else:
                with st.spinner("Agents are analyzing the literature..."):
                    orchestrator = NexGapOrchestrator(api_key)
                    st.session_state.data = orchestrator.run_pipeline(uploaded_files)
                    st.session_state.analysis_complete = True
                    st.success("Analysis Complete!")

    # --- MAIN UI ROUTING (ROLE-BASED) ---
    if not st.session_state.analysis_complete:
        st.title("NEXGAP: Autonomous Research Gap Discovery")
        st.info("Upload PDFs in the sidebar and click 'Run Analysis' to begin.")

    else:
        data = st.session_state.data
        
        # ----------------------------------------
        # RESEARCHER VIEW
        # ----------------------------------------
        if st.session_state.role == "researcher":
            st.title("NEXGAP: Literature Insights")
            st.markdown("Autonomous analysis of the uploaded research pool.")
            
            st.subheader("Structural Observations")
            for gap in data['structural']:
                if "well-balanced" in gap:
                    st.success(gap)
                else:
                    st.warning(gap)
                    
            st.markdown("---")
            
            st.subheader("🤖 AI-Inferred Research Gaps")
            
            # Parse the structured LLM output
            raw_text = data['refined']
            
            # If there was an API error, just show the error
            if "Reasoning Error" in raw_text:
                st.error(raw_text)
            else:
                gaps = raw_text.split("---")
                
                gap_counter = 1
                for gap in gaps:
                    if gap.strip():
                        # Extract the fields using basic string splitting
                        try:
                            title = gap.split("GAP_TITLE:")[1].split("REASONING:")[0].strip()
                            reasoning = gap.split("REASONING:")[1].split("EVIDENCE_QUOTE:")[0].strip()
                            evidence = gap.split("EVIDENCE_QUOTE:")[1].split("DIRECTION:")[0].strip()
                            direction = gap.split("DIRECTION:")[1].strip()
                            
                            st.markdown(f"### Gap {gap_counter}: {title}") # UPDATE THIS LINE
                            gap_counter += 1
                            
                            st.markdown(f"**The Gap:** {reasoning}")
                            st.markdown(f"**Future Direction:** {direction}")
                            
                            # The Interactive Widget!
                            with st.expander("🔍 View Source Evidence"):
                                st.info(f"*{evidence}*")
                                
                            st.markdown("<br>", unsafe_allow_html=True)
                            
                        except IndexError:
                            # Fallback if the LLM breaks the strict formatting
                            st.markdown(gap)

        # ----------------------------------------
        # DEVELOPER VIEW
        # ----------------------------------------
        elif st.session_state.role == "developer":
            st.title("NEXGAP: Developer Diagnostics")
            
            num_papers = len(data['filenames'])
            avg_sim = np.mean(data['matrix'][np.triu_indices(num_papers, k=1)])
            num_clusters = len(np.unique(data['clusters']))
            
            st.subheader("Pipeline Telemetry")
            col1, col2, col3 = st.columns(3)
            col1.metric("Documents Processed", str(num_papers))
            col2.metric("Semantic Clusters", str(num_clusters))
            col3.metric("Global Avg Similarity", f"{avg_sim:.3f}")
            
            st.markdown("---")
            
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.subheader("Raw Semantic Similarity Matrix")
                st.caption("Cosine similarity scores generated by Sentence Transformers.")
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(data['matrix'], annot=True, cmap="viridis", fmt=".2f", 
                            xticklabels=data['filenames'], yticklabels=data['filenames'], ax=ax)
                plt.xticks(rotation=45, ha='right')
                st.pyplot(fig)
                
            with col_right:
                st.subheader("Rule-Based Engine Logs")
                st.caption("Raw output from gap_logic.py constraints.")
                for gap in data['structural']:
                    st.code(f"[SYSTEM FLAG] {gap}")
                    
                st.subheader("Cluster Assignments")
                for i, filename in enumerate(data['filenames']):
                    st.text(f"Cluster {data['clusters'][i]}: {filename}")