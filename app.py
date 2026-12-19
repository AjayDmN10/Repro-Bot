"""
app.py
ReproBot: GitHub Issue Triage & Autonomous Reproduction Agent
Interactive Streamlit "Glass-Box" UI & Demonstration Simulator.
High-Aesthetic Executive Edition.
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from nlp_layer.preprocessor import preprocess_issue
from nlp_layer.schema_extractor import extract_issue_schema
from nlp_layer.completeness import check_completeness
from nlp_layer.hybrid_retriever import HybridDuplicateRetriever
from agent_layer.mcp_repo_server import MCPRepoServer
from agent_layer.graph import ReproBotGraph, ReproBotState


# --- Page Configuration ---
st.set_page_config(
    page_title="ReproBot • Autonomous Issue Triage & Reproduction",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- 5 Demonstration Scenarios Master Dictionary ---
SCENARIOS = {
    "spam": {
        "id": 1,
        "name": "1. Spam / Promotional Noise",
        "tag": "Layer 1 Early Exit",
        "icon": "🚫",
        "color": "#ef4444",
        "title": "Earn $5000 daily with crypto!! Click http://spam.link",
        "body": "Claim your free bitcoin bonus now! Guaranteed 500% returns in 24 hours. Contact telegram @fastcash or visit http://spam.link/airdrop to claim voucher immediately.",
        "summary": "Classifies as SPAM • Auto-closes issue • 0 sandbox execution runs",
    },
    "incomplete": {
        "id": 2,
        "name": "2. Incomplete Bug Report",
        "tag": "Layer 1 AI Assist Drafter",
        "icon": "⚠️",
        "color": "#f59e0b",
        "title": "The pricing module gives wrong numbers sometimes.",
        "body": "Checkout calculation appears broken. It computes weird figures when discounts are applied on some orders.",
        "summary": "Detects missing input triggers & symptoms • Applies 'needs-info' • Drafts targeted questions",
    },
    "duplicate": {
        "id": 3,
        "name": "3. Paraphrased Duplicate Bug",
        "tag": "Layer 1 Hybrid Search (MiniLM)",
        "icon": "🔁",
        "color": "#8b5cf6",
        "title": "Cart checkout turns into a minus balance if coupon exceeds 100 percent",
        "body": "When a promotional code of 110% is applied at checkout, the cart balance becomes negative instead of capping at zero or raising an invalid discount error.",
        "summary": "Semantic Sim ~0.89 crosses threshold • Links historical Issue #102 • 0 sandbox runs",
    },
    "confirmed": {
        "id": 4,
        "name": "4. Confirmed Crash Bug",
        "tag": "Layer 2 Autonomous Reproduction",
        "icon": "💥",
        "color": "#10b981",
        "title": "Calling calculator.divide(10, 0) crashes with ZeroDivisionError instead of returning None.",
        "body": "Steps to reproduce:\n1. Call `calculator.divide(10, 0)` in Python 3.11\nExpected: Return None or handled error\nActual: Crashes immediately with unhandled `ZeroDivisionError: division by zero`",
        "summary": "Valid complete bug • Reads calculator.py via MCP • Executes sandbox • NLI verifies ENTAILS",
    },
    "false_alarm": {
        "id": 5,
        "name": "5. False Alarm / Unreproducible",
        "tag": "Layer 2 NLI Critic Guard",
        "icon": "🛡️",
        "color": "#3b82f6",
        "title": "user_auth.validate_username('alice_99') crashes with KeyError.",
        "body": "Steps to reproduce:\n1. import demo_app.user_auth as auth\n2. auth.validate_username('alice_99')\nExpected: Return True\nActual: KeyError: 'user_id'",
        "summary": "Runs cleanly without error • NLI critic rejects KeyError after 3 retries • Marks UNCONFIRMED",
    },
}


# --- Initialize Session State for Widget Values ---
if "input_title_key" not in st.session_state:
    st.session_state["input_title_key"] = SCENARIOS["confirmed"]["title"]
if "input_body_key" not in st.session_state:
    st.session_state["input_body_key"] = SCENARIOS["confirmed"]["body"]
if "active_scenario_id" not in st.session_state:
    st.session_state["active_scenario_id"] = "confirmed"


def set_active_scenario(key_name: str):
    """Callback to properly populate text boxes on scenario selection."""
    sc = SCENARIOS[key_name]
    st.session_state["active_scenario_id"] = key_name
    st.session_state["input_title_key"] = sc["title"]
    st.session_state["input_body_key"] = sc["body"]


# --- Custom High-Aesthetic Modern CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1e293b;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1350px;
    }

    /* Executive Hero Header */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 26px 32px;
        color: #ffffff;
        box-shadow: 0 16px 36px -12px rgba(15, 23, 42, 0.35);
        margin-bottom: 24px;
        position: relative;
    }
    .hero-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(59, 130, 246, 0.2);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin-bottom: 12px;
    }
    .hero-heading {
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.2;
        margin-bottom: 8px;
        background: linear-gradient(135deg, #ffffff 0%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-desc {
        font-size: 1.02rem;
        color: #94a3b8;
        font-weight: 400;
        line-height: 1.5;
        max-width: 900px;
        margin-bottom: 16px;
    }
    .hero-metrics-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }
    .stat-chip {
        font-size: 0.8rem;
        font-weight: 600;
        padding: 6px 14px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.08);
        color: #cbd5e1;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    /* Scenario Selector Cards */
    .scenario-picker-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
    }
    .scenario-info-banner {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 12px;
        padding: 12px 18px;
        margin-top: 10px;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }

    /* Modern Pipeline Breadcrumbs */
    .pipeline-wrapper {
        background: #090d16;
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 22px;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
    }
    .step-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        padding: 6px 12px;
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.06);
        color: #94a3b8;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .step-pill-highlight {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: #ffffff;
        font-weight: 600;
        border: 1px solid #60a5fa;
        box-shadow: 0 0 16px rgba(37, 99, 235, 0.45);
    }
    .step-arrow {
        color: #475569;
        font-size: 0.82rem;
    }

    /* Metric Cards Grid */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 22px;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.02);
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Hacker Terminal */
    .terminal-container {
        background: #090d16;
        border: 1px solid #1e293b;
        border-radius: 14px;
        overflow: hidden;
        margin-top: 10px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .terminal-titlebar {
        background: #111827;
        padding: 10px 16px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #1e293b;
    }
    .terminal-dots {
        display: flex;
        gap: 6px;
    }
    .tdot { width: 10px; height: 10px; border-radius: 50%; }
    .tdot-red { background: #ef4444; }
    .tdot-yellow { background: #f59e0b; }
    .tdot-green { background: #10b981; }
    .terminal-content {
        padding: 18px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #38bdf8;
        line-height: 1.6;
        max-height: 280px;
        overflow-y: auto;
        white-space: pre-wrap;
    }

    /* GitHub Simulation Card */
    .github-box {
        border: 1px solid #d0d7de;
        border-radius: 12px;
        background: #ffffff;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        margin-top: 12px;
    }
    .github-header {
        background: #f6f8fa;
        padding: 16px 20px;
        border-bottom: 1px solid #d0d7de;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .gh-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-right: 4px;
    }
    .gh-bug { background: #cf222e; color: #fff; }
    .gh-info { background: #d4a72c; color: #fff; }
    .gh-dup { background: #6e7781; color: #fff; }
    .gh-confirmed { background: #1a7f37; color: #fff; }
    .gh-unconfirmed { background: #8250df; color: #fff; }
    .gh-spam { background: #24292f; color: #fff; }
</style>
""", unsafe_allow_html=True)


# --- Initialize Core Singletons ---
@st.cache_resource
def get_graph():
    repo = MCPRepoServer()
    retriever = HybridDuplicateRetriever()
    return ReproBotGraph(repo_server=repo, retriever=retriever)

@st.cache_resource
def get_repo_server():
    return MCPRepoServer()

graph = get_graph()
repo_server = get_repo_server()


# --- SIDEBAR: REPO INSPECTOR & HYPERPARAMETERS ---
with st.sidebar:
    st.markdown("### ⚡ ReproBot Engine")
    st.caption("Zero-ML Autonomous GitHub Issue Triage")
    st.divider()

    st.markdown("#### ⚙️ Hyperparameters")
    tau_threshold = st.slider(
        "Duplicate Threshold ($\\tau$)",
        min_value=0.50,
        max_value=0.95,
        value=0.78,
        step=0.01,
        help="Scores at or above this trigger duplicate early-exit."
    )
    alpha_weight = st.slider(
        "Semantic Fusion Weight ($\\alpha$)",
        min_value=0.0,
        max_value=1.0,
        value=0.65,
        step=0.05,
        help="Weight assigned to dense semantic embeddings vs. lexical TF-IDF."
    )

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        sandbox_mode = st.selectbox("Sandbox", options=["subprocess", "docker"], index=0)
    with col_sb2:
        max_retries = st.selectbox("Max Retries", options=[1, 2, 3, 5], index=2)

    st.divider()
    st.markdown("#### 📂 MCP Safe Codebase (`demo_app/`)")
    repo_files = repo_server.list_repo_files()
    for rf in repo_files:
        st.markdown(f"`📄 {rf}`")

    selected_file = st.selectbox("Inspect module source code", options=repo_files)
    if selected_file:
        file_content = repo_server.read_file(selected_file)
        with st.expander(f"View {selected_file}", expanded=False):
            st.code(file_content, language="python")

    st.divider()
    gemini_key_input = st.text_input(
        "Optional Gemini API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="If blank, uses local deterministic zero-shot semantic engine."
    )


# --- HERO BANNER ---
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">⚡ Industry-Aligned Capstone Architecture</div>
    <div class="hero-heading">ReproBot: Issue Triage & Reproduction Agent</div>
    <div class="hero-desc">
        A Zero-Model-Training Natural Language Processing & Agentic AI assistant that automates front-line GitHub issue triage,
        filters noise, resolves paraphrased duplicates, and autonomously reproduces genuine bugs in an isolated sandbox.
    </div>
    <div class="hero-metrics-bar">
        <span class="stat-chip">🎯 100% NLI Critic Precision</span>
        <span class="stat-chip">🛡️ 80% Layer-1 Early-Exit Savings</span>
        <span class="stat-chip">🔍 Hybrid TF-IDF + MiniLM Embeddings</span>
        <span class="stat-chip">🔒 MCP Isolated Sandbox (timeout=5s)</span>
    </div>
</div>
""", unsafe_allow_html=True)


# --- INTERACTIVE SCENARIO SELECTOR CARDS ---
st.markdown("#### ⚡ Viva Demonstration Scenarios")
st.caption("Click any scenario below to automatically load its specific bug report and trigger its unique pipeline branch:")

sc_col1, sc_col2, sc_col3, sc_col4, sc_col5 = st.columns(5)

with sc_col1:
    if st.button("🚫 1. Spam / Noise\nCrypto scam filter", use_container_width=True, on_click=set_active_scenario, args=("spam",)):
        pass

with sc_col2:
    if st.button("⚠️ 2. Incomplete Bug\nMissing slots ('needs-info')", use_container_width=True, on_click=set_active_scenario, args=("incomplete",)):
        pass

with sc_col3:
    if st.button("🔁 3. Paraphrase Dup\nMatches Issue #102", use_container_width=True, on_click=set_active_scenario, args=("duplicate",)):
        pass

with sc_col4:
    if st.button("💥 4. Confirmed Crash\nAutonomous reproduction", use_container_width=True, on_click=set_active_scenario, args=("confirmed",)):
        pass

with sc_col5:
    if st.button("🛡️ 5. False Alarm\nRejection after 3 retries", use_container_width=True, on_click=set_active_scenario, args=("false_alarm",)):
        pass

# Display current scenario banner
current_sc = SCENARIOS[st.session_state["active_scenario_id"]]
st.markdown(f"""
<div class="scenario-info-banner" style="border-left-color: {current_sc['color']};">
    <div>
        <strong>Active Scenario:</strong> {current_sc['name']} &nbsp;|&nbsp;
        <span style="color: #64748b;">{current_sc['summary']}</span>
    </div>
    <div>
        <span style="background: rgba(0,0,0,0.06); padding: 4px 10px; border-radius: 8px; font-weight: 600; font-size: 0.78rem;">
            {current_sc['tag']}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


# --- ISSUE SIMULATOR INPUT BOXES ---
st.markdown("#### 📝 Issue Simulator Workbench")
input_title = st.text_input("Issue Title", key="input_title_key")
input_body = st.text_area("Issue Description & Body", key="input_body_key", height=125)

run_btn = st.button("🚀 Run Triage & Reproduction Pipeline", type="primary", use_container_width=True)


# --- PIPELINE EXECUTION & RESULTS ---
if run_btn:
    initial_state = ReproBotState(
        issue_title=input_title,
        issue_body=input_body,
        sandbox_mode=sandbox_mode,
        alpha=alpha_weight,
        threshold=tau_threshold,
        max_retries=max_retries,
        api_key=gemini_key_input if gemini_key_input.strip() else None,
    )

    with st.spinner("⚡ Executing LangGraph Orchestration State Machine..."):
        result_state = graph.run(initial_state)

    # 1. State Machine Execution Flowchart Breadcrumbs
    st.markdown("### 🗺️ LangGraph Execution Pathway")
    chips = []
    for idx, step in enumerate(result_state.transitions):
        is_last = (idx == len(result_state.transitions) - 1)
        chip_cls = "step-pill-highlight" if is_last else "step-pill"
        chips.append(f"<span class='{chip_cls}'>{step}</span>")
        if not is_last:
            chips.append("<span class='step-arrow'>➔</span>")

    st.markdown(f"""
    <div class="pipeline-wrapper">
        {' '.join(chips)}
    </div>
    """, unsafe_allow_html=True)

    # 2. Executive Metric Cards Bar
    top_dup_score = result_state.duplicate_matches[0].hybrid_score if result_state.duplicate_matches else 0.0
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">Triage Verdict</div>
            <div class="metric-val" style="color: {current_sc['color']};">{result_state.final_verdict}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Issue Category</div>
            <div class="metric-val">{result_state.extracted_schema.issue_category.upper()}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Sandbox Runs</div>
            <div class="metric-val">{result_state.attempt_count} {"(Early Exit)" if result_state.attempt_count == 0 else "Execution(s)"}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Max Duplicate Similarity</div>
            <div class="metric-val">{top_dup_score:.2%} {"(Duplicate)" if result_state.top_duplicate else "(Unique)"}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 3. Interactive Deep-Dive Tabs
    st.markdown("### 🔬 Glass-Box Deep-Dive Inspector")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔬 1. NLP & Discourse Anatomy",
        "📋 2. Pydantic Slot Extraction",
        "🔍 3. Hybrid Duplicate Retrieval",
        "🧪 4. MCP Sandbox & NLI Critic",
        "💬 5. Simulated GitHub Issue View"
    ])

    # --- TAB 1: NLP & DISCOURSE ---
    with tab1:
        prep = result_state.preprocessed
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("##### 📄 Discourse Segmentation")
            st.caption("Splits conversational prose from technical tracebacks and code blocks:")
            st.markdown("**Cleaned Narrative Prose:**")
            st.info(prep.cleaned_prose if prep.cleaned_prose else "*(empty)*")

            st.markdown("**Segmented Stack Trace / Fenced Code:**")
            if prep.raw_trace:
                st.code(prep.raw_trace, language="text")
            else:
                st.caption("No stack traces or fenced code detected.")

        with c2:
            st.markdown("##### 🔠 Stopwords & Lemmatization")
            st.caption("Filters filler words while strictly preserving critical bug negations (`not`, `never`, `without`):")

            st.markdown(f"**Stopword Filtered Tokens ({len(prep.filtered_tokens)}):**")
            chips_html = []
            for tok in prep.filtered_tokens[:30]:
                is_neg = tok in {"not", "never", "no", "without", "none", "cannot"}
                style = "background: #fef2f2; color: #b91c1c; font-weight: 700; border: 1px solid #fecaca;" if is_neg else "background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0;"
                chips_html.append(f"<span style='display:inline-block; padding: 3px 8px; margin: 2px; border-radius: 6px; font-family: monospace; font-size: 0.75rem; {style}'>{tok}</span>")
            st.markdown(f"<div>{' '.join(chips_html)}</div>", unsafe_allow_html=True)

            st.markdown(f"**Dictionary Lemmatized Base Forms ({len(prep.lemmas)}):**")
            lemma_chips = [f"<span style='display:inline-block; padding: 3px 8px; margin: 2px; border-radius: 6px; font-family: monospace; font-size: 0.75rem; background: #f8fafc; border: 1px solid #e2e8f0;'>{lem}</span>" for lem in prep.lemmas[:30]]
            st.markdown(f"<div>{' '.join(lemma_chips)}</div>", unsafe_allow_html=True)

    # --- TAB 2: PYDANTIC SCHEMA ---
    with tab2:
        schema = result_state.extracted_schema
        st.markdown("##### 📋 Zero-Shot Constraint Schema Extraction")
        st.caption(f"Extraction Source: **{schema.extraction_source}** (Confidence: `{schema.confidence_score:.2f}`)")

        c_s1, c_s2, c_s3 = st.columns(3)
        with c_s1:
            st.metric("Issue Category", schema.issue_category.upper())
            st.metric("OS Environment", schema.os_environment or "Unspecified")
        with c_s2:
            st.metric("Runtime Version", schema.runtime_or_app_version or "Unspecified")
            st.metric("Reported Error Signal", schema.extracted_error_signal or "None")
        with c_s3:
            comp = result_state.completeness
            gate_label = "Passed" if comp and comp.is_complete else "Flagged (needs-info)"
            st.metric("Completeness Gate", gate_label)

        st.markdown("---")
        c_b1, c_b2 = st.columns(2)
        with c_b1:
            st.markdown("**Reported Actual Behavior:**")
            st.warning(schema.actual_behavior or "Not specified")
        with c_b2:
            st.markdown("**Expected Behavior:**")
            st.success(schema.expected_behavior or "Not specified")

        st.markdown("**Extracted Reproduction Steps:**")
        if schema.steps_to_reproduce:
            for s in schema.steps_to_reproduce:
                st.markdown(f"- {s}")
        else:
            st.caption("No sequential steps extracted.")

        with st.expander("View Raw Pydantic Model JSON", expanded=False):
            st.json(schema.model_dump())

    # --- TAB 3: HYBRID DUPLICATE RETRIEVAL ---
    with tab3:
        st.markdown("##### 🔍 Hybrid Lexical (TF-IDF) + Dense Semantic (MiniLM) Retrieval")
        st.caption(f"Score Formula: $S_{{hybrid}} = {alpha_weight:.2f} \\times \\text{{Sim}}_{{sem}} + {(1.0 - alpha_weight):.2f} \\times \\text{{Sim}}_{{lex}}$")

        if result_state.duplicate_matches:
            top_m = result_state.duplicate_matches[0]

            col_sc1, col_sc2, col_sc3 = st.columns(3)
            col_sc1.metric("Lexical Sim (TF-IDF)", f"{top_m.lexical_score:.4f}")
            col_sc2.metric("Semantic Sim (MiniLM)", f"{top_m.semantic_score:.4f}")
            col_sc3.metric("Fused Hybrid Score", f"{top_m.hybrid_score:.4f}")

            st.progress(
                float(min(1.0, top_m.hybrid_score)),
                text=f"Hybrid Score: {top_m.hybrid_score:.4f} vs Threshold: {tau_threshold:.2f}"
            )

            match_data = []
            for m in result_state.duplicate_matches:
                match_data.append({
                    "Issue ID": f"#{m.issue_id}",
                    "Historical Issue Title": m.title,
                    "Lexical Sim": f"{m.lexical_score:.4f}",
                    "Semantic Sim": f"{m.semantic_score:.4f}",
                    "Hybrid Score": f"{m.hybrid_score:.4f}",
                    "Verdict": "🔴 DUPLICATE" if m.is_duplicate else "⚪ Unique"
                })
            st.table(pd.DataFrame(match_data))

            if result_state.top_duplicate:
                st.error(f"🚨 **Duplicate Confirmed:** Crosses threshold $\\tau={tau_threshold:.2f}$ with **Issue #{result_state.top_duplicate.issue_id}** ({result_state.top_duplicate.title})")
            else:
                st.success(f"✅ **Unique Issue:** Top match did not cross threshold $\\tau={tau_threshold:.2f}$. Proceeds to Layer 2.")
        else:
            st.info("Duplicate search skipped for non-bug report.")

    # --- TAB 4: MCP SANDBOX & NLI CRITIC ---
    with tab4:
        st.markdown("##### 🧪 Autonomous Script Generation, Execution & NLI Critic")

        if result_state.repro_script:
            c_rp1, c_rp2 = st.columns([1, 1])
            with c_rp1:
                st.markdown("**Synthesized Reproduction Script (`temp_repro.py`):**")
                st.code(result_state.repro_script, language="python")

            with c_rp2:
                st.markdown("**Isolated Sandbox Terminal Logs:**")
                er = result_state.execution_result
                if er:
                    exit_badge = "🔴 Exit 1 (Crash)" if er.exit_code != 0 else "🟢 Exit 0 (Clean)"
                    st.caption(f"Status: {exit_badge} • Duration: `{er.execution_time_sec}s` • Mode: `{er.sandbox_mode}`")

                    raw_out = f"$ python temp_repro.py\n{er.stdout}\n{er.stderr}".strip()
                    st.markdown(f"""
                    <div class="terminal-container">
                        <div class="terminal-titlebar">
                            <div class="terminal-dots">
                                <span class="tdot tdot-red"></span>
                                <span class="tdot tdot-yellow"></span>
                                <span class="tdot tdot-green"></span>
                            </div>
                            <span style="font-size: 0.72rem; color: #94a3b8; font-family: monospace;">bash — 80x24</span>
                        </div>
                        <div class="terminal-content">{raw_out}</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("##### ⚖️ NLI Log-to-Symptom Critic Verdict")
            nli = result_state.nli_result
            if nli:
                if nli.verdict == "ENTAILS":
                    st.success(f"**Verifying Entailment (ENTAILS • Confidence: {nli.confidence:.2f}):**\n\n{nli.explanation}")
                elif nli.verdict == "AGENT_ERROR":
                    st.warning(f"**Script Setup Failure (AGENT_ERROR • Confidence: {nli.confidence:.2f}):**\n\n{nli.explanation}")
                else:
                    st.info(f"**Clean Run / Unmanifested Defect (NEUTRAL • Confidence: {nli.confidence:.2f}):**\n\n{nli.explanation}")
        else:
            st.info("No sandbox execution performed. Issue exited early at Layer 1 (0 compute cost).")

    # --- TAB 5: SIMULATED GITHUB THREAD ---
    with tab5:
        st.markdown("##### 💬 GitHub Web View Simulator")

        badge_classes = {
            "bug": "gh-bug",
            "needs-info": "gh-info",
            "duplicate": "gh-dup",
            "reproduced-confirmed": "gh-confirmed",
            "unconfirmed": "gh-unconfirmed",
            "spam": "gh-spam",
        }
        badges_markup = " ".join([
            f"<span class='gh-tag {badge_classes.get(l, 'gh-dup')}'>{l}</span>"
            for l in result_state.labels
        ])

        st.markdown(f"""
        <div class="github-box">
            <div class="github-header">
                <div style="font-size: 1.15rem; font-weight: 700; color: #1f2328;">
                    {input_title} <span style="color: #656d76; font-weight: 400;">#412</span>
                </div>
                <div>{badges_markup}</div>
            </div>
            <div style="padding: 18px 20px; background: #ffffff;">
                <div style="font-size: 0.82rem; color: #656d76; margin-bottom: 8px;">
                    <strong>octocat</strong> opened this issue • <em>just now</em>
                </div>
                <div style="font-size: 0.95rem; line-height: 1.6; color: #1f2328; margin-bottom: 16px;">
                    {input_body}
                </div>
                <hr style="border: 0; border-top: 1px solid #d0d7de; margin: 16px 0;">
                <div style="font-size: 0.82rem; color: #1a7f37; font-weight: 700; margin-bottom: 8px;">
                    🤖 ReproBot [bot] commented • <em>autonomous triage</em>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(result_state.maintainer_comment)
