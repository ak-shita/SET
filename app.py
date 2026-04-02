import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
from dotenv import load_dotenv

from src.agents import NexGapOrchestrator

load_dotenv()

st.set_page_config(page_title="NEXGAP", layout="wide")

# -------------------------------
# SESSION STATE INIT
# -------------------------------
if 'role' not in st.session_state:
    st.session_state.role = None

if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
    st.session_state.data = None


# -------------------------------
# LOGIN
# -------------------------------
if st.session_state.role is None:
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.title("NEXGAP Login")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

            if submit:
                if username == "researcher" and password == "user123":
                    st.session_state.role = "researcher"
                    st.rerun()

                elif username == "admin" and password == "dev123":
                    st.session_state.role = "developer"
                    st.rerun()

                else:
                    st.error("Invalid credentials")


# -------------------------------
# MAIN APP
# -------------------------------
else:
    api_key = os.getenv("GEMINI_API_KEY")

    # SIDEBAR
    with st.sidebar:
        st.title("System Controls")
        st.info(f"Logged in as: **{st.session_state.role.title()}**")

        if st.button("Logout", use_container_width=True):
            st.session_state.role = None
            st.session_state.analysis_complete = False
            st.session_state.data = None
            st.rerun()

        st.markdown("---")

        uploaded_files = st.file_uploader(
            "Upload Research PDFs",
            accept_multiple_files=True,
            type=['pdf']
        )

        st.markdown("---")

        if st.button("Run Analysis", type="primary", use_container_width=True):
            if not uploaded_files or len(uploaded_files) < 2:
                st.error("Please upload at least 2 papers.")
            else:
                with st.spinner("Analyzing research papers..."):
                    orchestrator = NexGapOrchestrator(api_key)
                    st.session_state.data = orchestrator.run_pipeline(uploaded_files)
                    st.session_state.analysis_complete = True
                    st.success("Analysis Complete!")

    # -------------------------------
    # MAIN CONTENT
    # -------------------------------
    if not st.session_state.analysis_complete or st.session_state.data is None:
        st.title("NEXGAP: Autonomous Research Gap Discovery")
        st.info("Upload at least 2 PDFs and click 'Run Analysis'.")

    else:
        data = st.session_state.data

        # =========================================
        # 🔬 RESEARCHER VIEW
        # =========================================
        if st.session_state.role == "researcher":

            st.title("NEXGAP: Research Insights")

            # STRUCTURAL
            st.subheader("📌 Structural Observations")
            for gap in data.get('structural', []):
                if "balanced" in gap:
                    st.success(gap)
                else:
                    st.warning(gap)

            # AI GAPS
            st.markdown("---")
            st.subheader("🤖 Research Opportunities")

            raw_text = data.get('refined', "")

            if not raw_text:
                st.warning("No LLM output available.")
            elif "Reasoning Error" in raw_text:
                st.error(raw_text)
            else:
                gaps = raw_text.split("---")

                for gap in gaps:
                    if gap.strip():
                        try:
                            title = gap.split("GAP_TITLE:")[1].split("REASONING:")[0].strip()
                            reasoning = gap.split("REASONING:")[1].split("RESEARCH_QUESTION:")[0].strip()
                            research_q = gap.split("RESEARCH_QUESTION:")[1].split("HYPOTHESIS:")[0].strip()
                            hypothesis = gap.split("HYPOTHESIS:")[1].split("EVIDENCE_QUOTE:")[0].strip()
                            evidence = gap.split("EVIDENCE_QUOTE:")[1].split("DIRECTION:")[0].strip()
                            direction = gap.split("DIRECTION:")[1].strip()

                            st.markdown(f"### 🔍 {title}")
                            st.write(f"**Why this gap exists:** {reasoning}")
                            st.write(f"**Research Question:** {research_q}")
                            st.write(f"**Hypothesis:** {hypothesis}")
                            st.write(f"**Suggested Direction:** {direction}")

                            with st.expander("📖 Evidence"):
                                st.info(evidence)

                            st.markdown("---")

                        except:
                            st.code(gap)

            # NOVELTY
            st.subheader("📊 Paper Novelty Analysis")
            for paper, info in data.get('novelty', {}).items():
                st.markdown(f"**{paper}**")
                st.write(f"Novelty Score: {info.get('novelty_score', 0):.2f}")
                st.write(f"Assessment: {info.get('label', 'N/A')}")
                st.markdown("---")

            # ✅ FIXED LOCATION
            st.subheader("🧩 Missing Research Opportunities")

            combos = data.get('missing_combinations', [])

            if not combos:
                st.info("No missing combinations detected.")
            else:
                for method, domain in combos:
                    st.markdown(f"""
**Idea:** Apply *{method}* in *{domain}*

→ Research Question:
Can {method} improve performance in {domain} tasks?

→ Why it's interesting:
This combination is not present in current literature set.
""")

        # =========================================
        # ⚙️ DEVELOPER VIEW
        # =========================================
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

                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(
                    data['matrix'],
                    annot=True,
                    cmap="viridis",
                    fmt=".2f",
                    xticklabels=data['filenames'],
                    yticklabels=data['filenames'],
                    ax=ax
                )
                plt.xticks(rotation=45, ha='right')
                st.pyplot(fig)

            with col_right:
                st.subheader("Rule-Based Engine Logs")

                for gap in data['structural']:
                    st.code(f"[SYSTEM FLAG] {gap}")

                st.subheader("Cluster Assignments")

                for i, filename in enumerate(data['filenames']):
                    st.text(f"Cluster {data['clusters'][i]}: {filename}")