import streamlit as st
import time
import sys
import os
import datetime
from google import genai
import streamlit.components.v1 as components

# Ensure src modules are discoverable
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from scraper import web_search_and_extract
from nlp_engine import NLPEngine
from quantum_engine import QuantumEngine
from credibility_bias import CredibilityBiasEngine
from answer_validator import validate_and_score, detect_question_type

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="LogicAI – Quantum QA System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state.history = []
if "results" not in st.session_state:
    st.session_state.results = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "rerun_query" not in st.session_state:
    st.session_state.rerun_query = None

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS  (glassmorphism · gradients · Inter font · dark-blue/purple)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary: transparent;
    --bg-secondary: transparent;
    --accent-1: #D1D5DB;
    --accent-2: #9CA3AF;
    --accent-3: #FFFFFF;
    --text-primary: #111827;
    --text-secondary: #6B7280;
    --card-bg: rgba(255, 255, 255, 0.45);
    --card-border: rgba(0, 0, 0, 0.08);
    --glass-blur: blur(24px);
    --success: #16a34a;
    --warning: #d97706;
    --danger: #dc2626;
}

/* ── Global ──────────────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: transparent !important;
    color: var(--text-primary) !important;
}

/* Allow pointer events to pass through to the Spline background */
[data-testid="stAppViewContainer"], [data-testid="stApp"], .main .block-container {
    pointer-events: none !important;
}

/* Re-enable pointer events for the actual interactive UI */
[data-testid="stSidebar"], 
[data-testid="stHeader"], 
div.stMarkdown, 
div.stForm, 
div.stButton, 
[data-testid="stTextInput"],
[data-testid="stExpander"],
[data-testid="stMetric"],
[data-testid="stDataFrame"],
.glass-card,
.answer-card,
.score-card {
    pointer-events: auto !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0A0A 0%, #1F2937 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
}
[data-testid="stSidebar"] * {
    color: #9CA3AF !important;
}
[data-testid="stSidebar"] svg {
    fill: #9CA3AF !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    font-weight: 600 !important;
    color: #D1D5DB !important;
    transition: color 0.3s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label:hover {
    color: #FFFFFF !important;
    text-shadow: 0 0 8px rgba(255, 255, 255, 0.3);
}

/* ── Glass Card ──────────────────────────────────────────────────────────── */
.glass-card {
    background: var(--card-bg);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.08);
}

/* ── Answer Card (accent border) ─────────────────────────────────────────── */
.answer-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.7) 0%, rgba(209,213,219,0.3) 100%);
    backdrop-filter: var(--glass-blur);
    border: 1px solid rgba(0,0,0,0.08);
    border-left: 4px solid #1F2937;
    border-radius: 16px;
    padding: 28px 32px;
    margin: 20px 0;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.6), 0 4px 20px rgba(0,0,0,0.05);
    animation: fadeSlideIn 0.6s ease-out;
}

/* ── Score Card ──────────────────────────────────────────────────────────── */
.score-card {
    background: var(--card-bg);
    backdrop-filter: var(--glass-blur);
    border: 1px solid var(--card-border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    text-align: center;
    animation: fadeSlideIn 0.5s ease-out;
}
.score-card h4 {
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin: 0 0 6px 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.score-card .score-value {
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #111827, #6B7280);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

/* ── Progress Bar ────────────────────────────────────────────────────────── */
.progress-container {
    background: rgba(255,255,255,0.06);
    border-radius: 10px;
    overflow: hidden;
    height: 10px;
    margin: 8px 0 16px 0;
}
.progress-bar {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #9CA3AF, #1F2937);
    transition: width 1.2s cubic-bezier(0.25, 0.46, 0.45, 0.94);
    animation: progressGlow 2s ease-in-out infinite alternate;
}

/* ── Bias Badge ──────────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.3px;
}
.badge-green  { background: rgba(34,197,94,0.15);  color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
.badge-amber  { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
.badge-red    { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

/* ── Title Gradient ──────────────────────────────────────────────────────── */
.main-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #111827;
    text-shadow: 0 1px 1px rgba(255,255,255,0.8);
    text-align: center;
    margin-bottom: 4px;
    animation: fadeSlideIn 0.8s ease-out;
}
.sub-title {
    text-align: center;
    font-size: 1rem;
    font-weight: 400;
    color: var(--text-secondary);
    margin-bottom: 32px;
    animation: fadeSlideIn 1s ease-out;
}

/* ── Gradient Button ─────────────────────────────────────────────────────── */
[data-testid="stFormSubmitButton"] > button,
div.stButton > button {
    background: linear-gradient(135deg, #FFFFFF 0%, #D1D5DB 100%) !important;
    color: #111827 !important;
    border: 1px solid rgba(0,0,0,0.1) !important;
    border-top: 1px solid rgba(255,255,255,0.8) !important;
    border-radius: 12px !important;
    padding: 0.6rem 2.2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.3s ease !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,1), 0 4px 10px rgba(0,0,0,0.1) !important;
}
[data-testid="stFormSubmitButton"] > button:hover,
div.stButton > button:hover {
    background: linear-gradient(135deg, #FFFFFF 0%, #E5E7EB 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,1), 0 6px 15px rgba(0,0,0,0.15) !important;
}

/* ── Input Box ───────────────────────────────────────────────────────────── */
[data-testid="stTextInput"] input {
    background: linear-gradient(180deg, #F9FAFB 0%, #F3F4F6 100%) !important;
    border: 1px solid rgba(0,0,0,0.15) !important;
    border-radius: 14px !important;
    color: #111827 !important;
    font-size: 1.05rem !important;
    padding: 14px 20px !important;
    transition: all 0.3s ease !important;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.05), 0 1px 0 rgba(255,255,255,0.8) !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: #9CA3AF !important;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.05), 0 0 0 3px rgba(156,163,175,0.3) !important;
}

/* ── Metric override ─────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 14px;
}
[data-testid="stMetric"] label {
    color: var(--text-secondary) !important;
}

/* ── Dataframe ───────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ── Divider override ────────────────────────────────────────────────────── */
hr {
    border-color: var(--card-border) !important;
}

/* ── History item ────────────────────────────────────────────────────────── */
.history-item {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    cursor: pointer;
    transition: background 0.25s ease;
}
.history-item:hover {
    background: rgba(99,102,241,0.1);
}
.history-query {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--text-primary);
    margin: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.history-time {
    font-size: 0.7rem;
    color: var(--text-secondary);
    margin: 2px 0 0 0;
}

/* ── Animations ──────────────────────────────────────────────────────────── */
@keyframes fadeSlideIn {
    0%   { opacity: 0; transform: translateY(14px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes progressGlow {
    0%   { filter: brightness(1); }
    100% { filter: brightness(1.3); }
}
@keyframes spin {
    0%   { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.custom-spinner {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 40px 0;
    animation: fadeSlideIn 0.4s ease-out;
}
.custom-spinner .ring {
    width: 48px;
    height: 48px;
    border: 4px solid rgba(99,102,241,0.15);
    border-top: 4px solid var(--accent-1);
    border-radius: 50%;
    animation: spin 0.9s linear infinite;
    margin-bottom: 16px;
}
.custom-spinner p {
    color: var(--text-secondary);
    font-size: 0.9rem;
    font-weight: 500;
}

/* ── Section header ──────────────────────────────────────────────────────── */
.section-header {
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 28px 0 16px 0;
    display: flex;
    align-items: center;
    gap: 10px;
    animation: fadeSlideIn 0.5s ease-out;
}

/* ── Source link ──────────────────────────────────────────────────────────── */
.source-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0,0,0,0.05);
    border: 1px solid rgba(0,0,0,0.1);
    border-radius: 8px;
    padding: 6px 14px;
    color: #4B5563 !important;
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 500;
    transition: background 0.25s ease;
}
.source-link:hover {
    background: rgba(0,0,0,0.1);
}

/* ── Expander ────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid var(--card-border) !important;
    border-radius: 14px !important;
    background: var(--card-bg) !important;
}

/* ── Spline Fullscreen ───────────────────────────────────────────────────── */
iframe[src*="my.spline.design"] {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: -1 !important;
    border: none !important;
    pointer-events: auto !important;
}

/* Hide default streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── LOGIC AI SPLINE BACKGROUND ──
components.iframe("https://my.spline.design/nexbotrobotcharacterconcept-YyLfjk7RsVd53YeRHGP1bXGE/", height=0)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    return NLPEngine(), QuantumEngine(), CredibilityBiasEngine()

nlp_engine, quantum_engine, cb_engine = load_models()

# ══════════════════════════════════════════════════════════════════════════════
# GEMINI INIT
# ══════════════════════════════════════════════════════════════════════════════
API_KEY = "AIzaSyCUGjwAiZ-pF2ya6tYp760gWGBkAzgiWNY"
os.environ["GEMINI_API_KEY"] = API_KEY
os.environ["GOOGLE_API_KEY"] = API_KEY

try:
    client = genai.Client()
    nlp_engine.gemini_client = client
except Exception as e:
    st.error(f"Failed to initialize Gemini: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TRUST SCORE CALCULATION (unchanged)
# ══════════════════════════════════════════════════════════════════════════════
def calculate_final_trust_score(nlp_score, quantum_score, llm_confidence_score, cred_score, bias_compound):
    bias_penalty = (bias_compound * 10.0)
    adjusted_cred = max(0, cred_score - bias_penalty)
    final_score = (0.4 * nlp_score) + (0.3 * quantum_score) + (0.2 * (llm_confidence_score * 100)) + (0.1 * adjusted_cred)
    return min(max(final_score, 0.0), 100.0)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 16px 0 8px 0;">
        <div style="font-size:2.4rem; margin-bottom:4px;">🧠</div>
        <div style="font-size:1.15rem; font-weight:700; background:linear-gradient(135deg,#1F2937,#4B5563);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;">LogicAI</div>
        <div style="font-size:0.72rem; color:#6B7280; margin-top:2px;">Quantum-Inspired QA Engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio("Navigation", ["🏠 Home", "📜 History", "ℹ️ About"], label_visibility="collapsed")

    # ── History panel in sidebar ──────────────────────────────────────────
    if st.session_state.history:
        st.markdown("---")
        st.markdown('<p style="font-size:0.78rem;font-weight:600;color:#111827;text-transform:uppercase;letter-spacing:0.5px;">Recent Queries</p>', unsafe_allow_html=True)
        for i, h in enumerate(reversed(st.session_state.history[-8:])):
            col_h1, col_h2 = st.columns([5, 1])
            with col_h1:
                st.markdown(f"""
                <div class="history-item">
                    <p class="history-query">🔍 {h['query'][:50]}</p>
                    <p class="history-time">{h['time']}</p>
                </div>
                """, unsafe_allow_html=True)
            with col_h2:
                if st.button("↩", key=f"rerun_{i}", help="Re-run this query"):
                    st.session_state.rerun_query = h['query']
                    st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
if page == "ℹ️ About":
    st.markdown('<h1 class="main-title">About LogicAI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">An AI-powered Question Answering System for research-grade answers</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="glass-card">
            <h3 style="color:#111827; margin-top:0;">🎯 Project Overview</h3>
            <p style="color:#4B5563; line-height:1.7;">
                LogicAI is a <b>Retrieval-Augmented Generation (RAG)</b> system that combines 
                web scraping, NLP semantic analysis, quantum-inspired similarity ranking, 
                and credibility/bias assessment to deliver high-confidence answers to 
                natural language questions.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="glass-card">
            <h3 style="color:#111827; margin-top:0;">🛠️ Tech Stack</h3>
            <ul style="color:#4B5563; line-height:2;">
                <li><b>SentenceTransformer</b> – all-MiniLM-L6-v2 embeddings</li>
                <li><b>RoBERTa</b> – roberta-base-squad2 extractive QA</li>
                <li><b>Flan-T5 Large</b> – generative fallback</li>
                <li><b>Quantum Fidelity</b> – |⟨ψ|φ⟩|² amplitude encoding</li>
                <li><b>VADER</b> – sentiment-based bias detection</li>
                <li><b>DuckDuckGo</b> – web search retrieval</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card" style="text-align:center; margin-top:8px;">
        <h3 style="color:#111827; margin-top:0;">📐 Ranking Formula</h3>
        <p style="color:#4B5563; font-size:1.05rem; font-family:monospace;">
            Final Score = (0.4 × NLP) + (0.3 × Quantum) + (0.2 × QA Confidence) + (0.1 × Credibility) + NER Boost − Penalty
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card" style="text-align:center;">
        <p style="color:#6B7280; margin:0;">Developed for <b style="color:#4B5563;">B.Tech CSE Mini Project</b> — LogicAI Team</p>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📜 History":
    st.markdown('<h1 class="main-title">Query History</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Your previous searches and their top answers</p>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:48px;">
            <p style="font-size:2rem; margin-bottom:12px;">📭</p>
            <p style="color:#6B7280;">No queries yet. Go to <b>Home</b> and ask a question!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, h in enumerate(reversed(st.session_state.history)):
            st.markdown(f"""
            <div class="glass-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:600; color:#111827;">#{len(st.session_state.history) - i}</span>
                    <span style="font-size:0.75rem; color:#6B7280;">{h['time']}</span>
                </div>
                <p style="font-size:1.05rem; font-weight:600; color:#111827; margin:0 0 8px 0;">🔍 {h['query']}</p>
                <p style="color:#6B7280; margin:0;">✅ {h['answer'][:150]}{'…' if len(h['answer']) > 150 else ''}</p>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME (main search & results)
# ══════════════════════════════════════════════════════════════════════════════
else:
    # ── Header ───────────────────────────────────────────────────────────
    st.markdown('<h1 class="main-title">AI Answering System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Powered by NLP, Quantum-Inspired Ranking & Credibility Analysis</p>', unsafe_allow_html=True)

    # ── Query Input ──────────────────────────────────────────────────────
    # Check for rerun query
    default_query = ""
    if st.session_state.rerun_query:
        default_query = st.session_state.rerun_query
        st.session_state.rerun_query = None

    with st.form("query_form", clear_on_submit=False):
        col_input, col_btn = st.columns([6, 1])
        with col_input:
            query = st.text_input(
                "Ask a question",
                value=default_query,
                placeholder="Ask any question...",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("🔍 Search", use_container_width=True)

    # ── Pipeline Execution ───────────────────────────────────────────────
    if submitted and query:
        # Loading animation
        spinner_placeholder = st.empty()
        spinner_placeholder.markdown("""
        <div class="custom-spinner">
            <div class="ring"></div>
            <p>Searching the web & analyzing sources…</p>
        </div>
        """, unsafe_allow_html=True)

        # 1. Web Search
        docs = web_search_and_extract(query, num_results=5)

        if not docs:
            spinner_placeholder.empty()
            st.error("Could not retrieve documents. Please try a different query.")
        else:
            import pandas as pd
            import nltk
            from nltk.tokenize import word_tokenize
            from nltk.corpus import stopwords
            try:
                stopwords.words('english')
            except:
                nltk.download('stopwords', quiet=True)
                nltk.download('punkt', quiet=True)
                nltk.download('punkt_tab', quiet=True)

            results = []
            seen_answers = set()

            # ── Step 1: Candidate Answer Generation ──────────────────
            spinner_placeholder.markdown("""
            <div class="custom-spinner">
                <div class="ring"></div>
                <p>Extracting precise answers with RoBERTa QA model…</p>
            </div>
            """, unsafe_allow_html=True)

            candidates = []
            for doc in docs:
                exact_answer, llm_conf = nlp_engine.extract_exact_answer(query, doc['content'])
                ans_key = exact_answer.strip().lower()[:40]
                if ans_key in seen_answers:
                    continue
                seen_answers.add(ans_key)
                candidates.append({
                    "doc": doc,
                    "answer": exact_answer,
                    "llm_conf": llm_conf
                })

            # Hard fallback
            if not candidates:
                for doc in docs:
                    try:
                        from nltk.tokenize import sent_tokenize as _stok
                        sents = _stok(doc['content'])
                        best_sent = max(sents, key=len) if sents else doc['content'][:200]
                    except Exception:
                        best_sent = doc['content'][:200]
                    ans_key = best_sent.strip().lower()[:40]
                    if ans_key not in seen_answers:
                        seen_answers.add(ans_key)
                        candidates.append({
                            "doc": doc,
                            "answer": best_sent,
                            "llm_conf": 0.1
                        })

            if not candidates:
                spinner_placeholder.empty()
                st.error("Could not extract any answers. Please try rephrasing your question.")
                st.stop()

            answer_texts = [c["answer"] for c in candidates]

            # ── Step 2: NLP Semantic Similarity ──────────────────────
            spinner_placeholder.markdown("""
            <div class="custom-spinner">
                <div class="ring"></div>
                <p>Computing NLP semantic similarity scores…</p>
            </div>
            """, unsafe_allow_html=True)
            nlp_scores_01 = nlp_engine.calculate_semantic_similarities(query, answer_texts)

            # ── Step 3: Quantum-Inspired Similarity ──────────────────
            spinner_placeholder.markdown("""
            <div class="custom-spinner">
                <div class="ring"></div>
                <p>Computing quantum-inspired similarity scores…</p>
            </div>
            """, unsafe_allow_html=True)
            import numpy as np
            query_vec = nlp_engine.get_embeddings([query])[0]
            ans_vecs = nlp_engine.get_embeddings(answer_texts)
            quantum_scores_01 = quantum_engine.get_quantum_scores(query_vec, ans_vecs)

            # ── Step 4: Validation & Credibility ─────────────────────
            spinner_placeholder.markdown("""
            <div class="custom-spinner">
                <div class="ring"></div>
                <p>Validating answers & evaluating credibility…</p>
            </div>
            """, unsafe_allow_html=True)

            q_type = detect_question_type(query)
            for i, c in enumerate(candidates):
                doc = c["doc"]
                cred_score = cb_engine.assess_credibility(doc['url'], len(doc['content']))
                bias_cat, bias_val = cb_engine.detect_bias(doc['content'])

                nlp_s = nlp_scores_01[i]
                qnt_s = quantum_scores_01[i]
                cred_s = cred_score / 100.0
                qa_conf = c['llm_conf']

                is_valid, ner_boost, ner_penalty = validate_and_score(query, c["answer"])

                raw_score = (0.4 * nlp_s + 0.3 * qnt_s + 0.2 * qa_conf + 0.1 * cred_s)
                adjusted = raw_score + ner_boost - ner_penalty
                trust_score = round(min(max(adjusted, 0.0), 1.0) * 100, 2)

                results.append({
                    "Answer": c["answer"],
                    "NLP Score": round(nlp_s, 4),
                    "Quantum Score": round(qnt_s, 4),
                    "Credibility": round(cred_s, 2),
                    "Final Trust Score": trust_score,
                    "title": doc['title'],
                    "url": doc['url'],
                    "content": doc['content'],
                    "bias_cat": bias_cat,
                    "llm_conf": c['llm_conf']
                })

            # Sort & rank
            results = sorted(results, key=lambda x: x['Final Trust Score'], reverse=True)
            for idx, res in enumerate(results):
                res["Rank"] = idx + 1

            spinner_placeholder.empty()

            # Save to session state
            st.session_state.results = results
            st.session_state.last_query = query

            # Save to history
            st.session_state.history.append({
                "query": query,
                "answer": results[0]["Answer"],
                "time": datetime.datetime.now().strftime("%I:%M %p, %b %d"),
            })

    # ══════════════════════════════════════════════════════════════════
    # DISPLAY RESULTS
    # ══════════════════════════════════════════════════════════════════
    results = st.session_state.results
    if results:
        top = results[0]
        import pandas as pd
        import nltk
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words('english'))
        except:
            stop_words = set()

        # ── Main Content (left) + Score Dashboard (right) ────────
        col_main, col_scores = st.columns([3, 1], gap="large")

        with col_main:
            # ── Answer Card ──────────────────────────────────────
            st.markdown(f"""
            <div class="answer-card">
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">
                    <span style="font-size:1.4rem;">🎯</span>
                    <span style="font-size:1.1rem; font-weight:700; color:#111827;">Top Ranked Answer</span>
                </div>
                <p style="font-size:1.15rem; color:#111827; line-height:1.7; margin:0 0 16px 0;">
                    {top['Answer']}
                </p>
                <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
                    <a href="{top['url']}" target="_blank" class="source-link">
                        🔗 {top['title'][:60]}{'…' if len(top['title']) > 60 else ''}
                    </a>
                    <span style="font-size:0.78rem; color:#6B7280;">Trust Score: <b style="color:#111827;">{top['Final Trust Score']:.1f}%</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Ranking Comparison Table ─────────────────────────
            st.markdown('<div class="section-header">📊 Ranking Comparison</div>', unsafe_allow_html=True)

            df = pd.DataFrame(results)[["Rank", "Answer", "NLP Score", "Quantum Score", "Final Trust Score"]]
            # Truncate answers for table display
            df["Answer"] = df["Answer"].apply(lambda x: x[:80] + "…" if len(x) > 80 else x)

            def highlight_top(row):
                if row['Rank'] == 1:
                    return ['background-color: rgba(99,102,241,0.15); font-weight: bold'] * len(row)
                return [''] * len(row)

            styled_df = df.style.apply(highlight_top, axis=1).format({
                "NLP Score": "{:.4f}",
                "Quantum Score": "{:.4f}",
                "Final Trust Score": "{:.1f}%"
            })
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            # ── NLP vs Quantum Bar Chart ─────────────────────────
            st.markdown('<div class="section-header">📈 NLP vs Quantum Score Comparison</div>', unsafe_allow_html=True)
            chart_data = pd.DataFrame({
                "Candidate": [f"#{r['Rank']}" for r in results],
                "NLP Score": [r["NLP Score"] for r in results],
                "Quantum Score": [r["Quantum Score"] for r in results],
            }).set_index("Candidate")
            st.bar_chart(chart_data, color=["#6366f1", "#a855f7"])

            # ── Explainability ───────────────────────────────────
            st.markdown('<div class="section-header">💡 Explainability & Insights</div>', unsafe_allow_html=True)
            keywords = [word for word in word_tokenize(st.session_state.last_query.lower()) if word.isalnum() and word not in stop_words]

            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.markdown(f"""
                <div class="glass-card">
                    <h4 style="color:#111827; margin-top:0;">🔬 Question Analysis</h4>
                    <p style="color:#6B7280; margin:4px 0;">Type: <b style="color:#111827;">{detect_question_type(st.session_state.last_query)}</b></p>
                    <p style="color:#6B7280; margin:4px 0;">Keywords: <b style="color:#111827;">{', '.join(keywords) if keywords else 'None'}</b></p>
                </div>
                """, unsafe_allow_html=True)
            with exp_col2:
                st.markdown(f"""
                <div class="glass-card">
                    <h4 style="color:#111827; margin-top:0;">📐 Scoring Formula</h4>
                    <p style="color:#6B7280; font-size:0.82rem; line-height:1.6; margin:4px 0;">
                        <b style="color:#1F2937;">40%</b> NLP Similarity · 
                        <b style="color:#a855f7;">30%</b> Quantum Fidelity · 
                        <b style="color:#4B5563;">20%</b> QA Confidence · 
                        <b style="color:#111827;">10%</b> Credibility<br>
                        + NER Entity Boost − Penalty
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="glass-card">
                <h4 style="color:#111827; margin-top:0;">📖 Score Definitions</h4>
                <ul style="color:#6B7280; line-height:2; font-size:0.88rem;">
                    <li><b style="color:#111827;">NLP Score</b> – SentenceTransformer (all-MiniLM-L6-v2) cosine similarity, min-max scaled [0→1]</li>
                    <li><b style="color:#111827;">Quantum Score</b> – L2-normalized fidelity |⟨ψ|φ⟩|², min-max scaled [0→1]</li>
                    <li><b style="color:#111827;">QA Confidence</b> – RoBERTa (roberta-base-squad2) span-extraction confidence</li>
                    <li><b style="color:#111827;">NER Boost/Penalty</b> – NLTK NER validates entity type vs question type</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            # ── Alternative Answers ──────────────────────────────
            if len(results) > 1:
                with st.expander("🔽 View Other Candidate Answers"):
                    for alt in results[1:]:
                        st.markdown(f"""
                        <div class="glass-card" style="margin-bottom:10px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                                <span style="font-weight:700; color:#111827;">Rank #{alt['Rank']}</span>
                                <span style="font-size:0.8rem; color:#6B7280;">Trust: {alt['Final Trust Score']:.1f}%</span>
                            </div>
                            <p style="color:#111827; margin:0 0 8px 0;">{alt['Answer']}</p>
                            <p style="font-size:0.78rem; color:#6B7280; margin:0;">
                                NLP: {alt['NLP Score']:.4f} · Quantum: {alt['Quantum Score']:.4f} · Credibility: {alt['Credibility']:.0%}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

        # ── Right Panel: Score Dashboard ─────────────────────────
        with col_scores:
            st.markdown('<div class="section-header" style="font-size:1rem;">📊 Score Dashboard</div>', unsafe_allow_html=True)

            # Credibility
            cred_pct = top['Credibility'] * 100
            cred_color = "#22c55e" if cred_pct >= 70 else ("#f59e0b" if cred_pct >= 40 else "#ef4444")
            st.markdown(f"""
            <div class="score-card">
                <h4>Credibility</h4>
                <p class="score-value" style="background:none; -webkit-text-fill-color:{cred_color};">{cred_pct:.0f}%</p>
                <div class="progress-container">
                    <div class="progress-bar" style="width:{cred_pct:.0f}%; background:{cred_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Bias Detection
            bias = top['bias_cat']
            if bias == "Neutral":
                badge_cls, badge_label = "badge-green", "Low Bias"
            elif bias == "Slightly Biased":
                badge_cls, badge_label = "badge-amber", "Medium Bias"
            else:
                badge_cls, badge_label = "badge-red", "High Bias"

            st.markdown(f"""
            <div class="score-card">
                <h4>Bias Detection</h4>
                <div style="margin:10px 0;">
                    <span class="badge {badge_cls}">{badge_label}</span>
                </div>
                <p style="font-size:0.75rem; color:#6B7280; margin:4px 0 0 0;">{bias}</p>
            </div>
            """, unsafe_allow_html=True)

            # Final Trust Score
            trust_color = "#22c55e" if top['Final Trust Score'] >= 60 else ("#f59e0b" if top['Final Trust Score'] >= 35 else "#ef4444")
            st.markdown(f"""
            <div class="score-card" style="border:1px solid rgba(99,102,241,0.3);">
                <h4>Final Trust Score</h4>
                <p class="score-value" style="font-size:2.2rem;">{top['Final Trust Score']:.1f}%</p>
                <div class="progress-container" style="height:12px;">
                    <div class="progress-bar" style="width:{min(top['Final Trust Score'], 100):.0f}%; background:linear-gradient(90deg,{trust_color},var(--accent-2));"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Source Website
            st.markdown(f"""
            <div class="score-card">
                <h4>Source Website</h4>
                <a href="{top['url']}" target="_blank" class="source-link" style="font-size:0.78rem; margin-top:8px;">
                    🌐 {top['title'][:35]}{'…' if len(top['title']) > 35 else ''}
                </a>
            </div>
            """, unsafe_allow_html=True)

    # ── Empty state (no results yet) ─────────────────────────────
    elif not results:
        st.markdown("""
        <div style="text-align:center; padding:80px 20px; animation: fadeSlideIn 1s ease-out;">
            <div style="font-size:4rem; margin-bottom:16px;">🔍</div>
            <p style="font-size:1.2rem; color:#6B7280; font-weight:500;">Enter a question above to get started</p>
            <p style="font-size:0.85rem; color:#6B7280; margin-top:8px;">
                Powered by RoBERTa QA · Flan-T5 · SentenceTransformer · Quantum Fidelity Ranking
            </p>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:24px 0 12px 0; border-top:1px solid rgba(255,255,255,0.06); margin-top:40px;">
    <p style="color:#475569; font-size:0.78rem; margin:0;">
        Developed for <b style="color:#1F2937;">B.Tech CSE Mini Project</b> — LogicAI Team · 2025
    </p>
</div>
""", unsafe_allow_html=True)
