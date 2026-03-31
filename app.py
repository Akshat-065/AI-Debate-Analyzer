"""
🧠 AI Debate Analyzer — Argument Strength Detection
A Streamlit web application for analyzing debate arguments using NLP and ML.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

from dataset import load_or_generate_dataset, compute_features, TOPICS
from model import DebateAnalyzer, FEATURE_COLS, LABEL_MAP

# ─── Page Configuration ──────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Debate Analyzer — Argument Strength Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Premium Look ─────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar styling ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li,
    section[data-testid="stSidebar"] label {
        color: #c4c4e4 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #fff !important;
    }

    /* ── Hero header ── */
    .hero-container {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(108,99,255,0.15) 0%, transparent 50%),
                    radial-gradient(circle at 70% 50%, rgba(0,210,255,0.1) 0%, transparent 50%);
        animation: rotate 20s linear infinite;
    }
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    .hero-container h1 {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff, #00d2ff, #a18cd1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 1;
    }
    .hero-container p {
        color: rgba(255,255,255,0.7);
        font-size: 1.05rem;
        font-weight: 300;
        position: relative;
        z-index: 1;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.02) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(108,99,255,0.4);
        box-shadow: 0 8px 32px rgba(108,99,255,0.15);
        transform: translateY(-2px);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff, #00d2ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 0.3rem;
    }

    /* ── Result cards ── */
    .result-strong {
        background: linear-gradient(135deg, rgba(0,200,117,0.08) 0%, rgba(0,200,117,0.03) 100%);
        border: 1px solid rgba(0,200,117,0.3);
        border-left: 4px solid #00c875;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .result-moderate {
        background: linear-gradient(135deg, rgba(255,183,77,0.08) 0%, rgba(255,183,77,0.03) 100%);
        border: 1px solid rgba(255,183,77,0.3);
        border-left: 4px solid #ffb74d;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .result-weak {
        background: linear-gradient(135deg, rgba(255,82,82,0.08) 0%, rgba(255,82,82,0.03) 100%);
        border: 1px solid rgba(255,82,82,0.3);
        border-left: 4px solid #ff5252;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .result-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(108,99,255,0.3);
    }

    /* ── Feature badge ── */
    .feature-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .badge-positive {
        background: rgba(0,200,117,0.15);
        color: #00c875;
        border: 1px solid rgba(0,200,117,0.3);
    }
    .badge-negative {
        background: rgba(255,82,82,0.15);
        color: #ff5252;
        border: 1px solid rgba(255,82,82,0.3);
    }
    .badge-neutral {
        background: rgba(255,183,77,0.15);
        color: #ffb74d;
        border: 1px solid rgba(255,183,77,0.3);
    }

    /* ── Explanation list ── */
    .explanation-item {
        padding: 0.6rem 1rem;
        border-radius: 10px;
        margin: 0.4rem 0;
        font-size: 0.92rem;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .explanation-positive { background: rgba(0,200,117,0.08); }
    .explanation-negative { background: rgba(255,82,82,0.08); }
    .explanation-neutral { background: rgba(255,183,77,0.08); }
    .explanation-suggestion { background: rgba(108,99,255,0.08); }

    /* ── Confidence bar ── */
    .confidence-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .confidence-bar-track {
        background: rgba(255,255,255,0.08);
        border-radius: 10px;
        height: 12px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .confidence-bar-fill-strong {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #00c875, #00e68a);
        transition: width 1s ease;
    }
    .confidence-bar-fill-moderate {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #ffb74d, #ffd54f);
        transition: width 1s ease;
    }
    .confidence-bar-fill-weak {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #ff5252, #ff8a80);
        transition: width 1s ease;
    }

    /* ── Tabs styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }

    /* ── Info box ── */
    .info-box {
        background: linear-gradient(135deg, rgba(108,99,255,0.1) 0%, rgba(0,210,255,0.05) 100%);
        border: 1px solid rgba(108,99,255,0.2);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: rgba(255,255,255,0.3);
        font-size: 0.8rem;
        margin-top: 3rem;
        padding: 1.5rem;
        border-top: 1px solid rgba(255,255,255,0.05);
    }

    /* ── Hide streamlit default elements ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── Initialize Session State ────────────────────────────────────────────────

@st.cache_resource
def init_analyzer(file_bytes=None, file_name=None):
    """Load dataset and train the model (cached)."""
    if file_bytes is not None:
        import io
        df = pd.read_csv(io.BytesIO(file_bytes))
        
        # Validation and processing
        if 'argument_text' not in df.columns:
            text_cols = [c for c in df.columns if 'text' in c.lower() or 'argument' in c.lower() or 'sentence' in c.lower()]
            if text_cols:
                df = df.rename(columns={text_cols[0]: 'argument_text'})
            else:
                st.error("❌ Dataset must contain an 'argument_text' or 'sentence' column.")
                return None, None
                
        # Downsample if too large
        if len(df) > 2000:
            st.info(f"⚡ Dataset contains {len(df)} rows. Sampling 2,000 rows to ensure optimal web app performance.")
            df = df.sample(n=2000, random_state=42).copy()

        missing_features = [col for col in FEATURE_COLS if col not in df.columns]
                
        if 'strength_label' not in df.columns:
            label_cols = [c for c in df.columns if 'label' in c.lower() or 'strength' in c.lower()]
            if label_cols:
                df = df.rename(columns={label_cols[0]: 'strength_label'})
            else:
                st.info("ℹ️ No 'strength_label' found. Generating pseudo-labels for training based on linguistic markers...")
                
                features_list = df['argument_text'].apply(compute_features).tolist()
                features_df = pd.DataFrame(features_list)
                
                for col in features_df.columns:
                    df[col] = features_df[col]
                    
                missing_features = [] # We just computed them
                
                def assign_pseudo_label(row):
                    points = 0
                    if row['evidence_count'] > 0: points += 2
                    if row['citation_count'] > 0: points += 1
                    if row['numeric_count'] > 0: points += 1
                    if row['connective_count'] > 0: points += 1
                    if row['strong_markers'] > 0: points += 1
                    if row['weak_markers'] > 0: points -= 2
                    if row['emotional_count'] > 0: points -= 1
                    
                    if points >= 3: return 'strong'
                    elif points >= 1: return 'moderate'
                    else: return 'weak'
                
                df['strength_label'] = df.apply(assign_pseudo_label, axis=1)

        # Process labels
        strength_to_label = {"strong": 2, "moderate": 1, "weak": 0}
        df["strength_label_encoded"] = df["strength_label"].astype(str).str.lower().map(strength_to_label)
        df = df.dropna(subset=["strength_label_encoded"])
        df["strength_label_encoded"] = df["strength_label_encoded"].astype(int)
        
        if 'topic' not in df.columns:
            df['topic'] = "Custom Dataset"

        # Check and compute missing features
        if missing_features:
            features_list = df['argument_text'].apply(compute_features).tolist()
            features_df = pd.DataFrame(features_list)
            for col in missing_features:
                df[col] = features_df[col]
    else:
        df = load_or_generate_dataset(n_samples=500)

    analyzer = DebateAnalyzer()
    analyzer.train(df)
    return df, analyzer


def render_hero():
    """Render the hero/header section."""
    st.markdown("""
    <div class="hero-container">
        <h1>🧠 AI Debate Analyzer</h1>
        <p>Argument Strength Detection powered by NLP &amp; Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)


def render_metric_cards(df):
    """Render overview metric cards."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df)}</div>
            <div class="metric-label">Total Arguments</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df['topic'].nunique()}</div>
            <div class="metric-label">Debate Topics</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-label">ML Models</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(FEATURE_COLS)}</div>
            <div class="metric-label">NLP Features</div>
        </div>
        """, unsafe_allow_html=True)


def render_analysis_result(result):
    """Render the argument analysis result with styled cards."""
    prediction = result["prediction"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]
    explanations = result["explanations"]
    features = result["features"]

    css_class = f"result-{prediction.lower()}"
    bar_class = f"confidence-bar-fill-{prediction.lower()}"

    # Color mapping
    colors = {"Strong": "#00c875", "Moderate": "#ffb74d", "Weak": "#ff5252"}
    emojis = {"Strong": "🟢", "Moderate": "🟡", "Weak": "🔴"}

    # Main result card
    st.markdown(f"""
    <div class="{css_class}">
        <div class="result-header">{emojis[prediction]} Argument Strength: {prediction}</div>
        <div style="color: rgba(255,255,255,0.6); font-size: 0.9rem;">
            Analyzed with {len(features)} NLP features across lexical, structural, and semantic dimensions
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence bar
    st.markdown(f"""
    <div class="confidence-container">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 600;">Confidence Score</span>
            <span style="font-weight: 800; color: {colors[prediction]}; font-size: 1.3rem;">{confidence * 100:.1f}%</span>
        </div>
        <div class="confidence-bar-track">
            <div class="{bar_class}" style="width: {confidence * 100}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Probability breakdown
    col1, col2, col3 = st.columns(3)
    for col, (label, prob) in zip([col1, col2, col3], probabilities.items()):
        with col:
            color = colors[label]
            st.markdown(f"""
            <div style="text-align: center; padding: 0.8rem; border-radius: 10px;
                        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);">
                <div style="font-size: 1.5rem; font-weight: 800; color: {color};">{prob * 100:.1f}%</div>
                <div style="font-size: 0.8rem; color: rgba(255,255,255,0.5); text-transform: uppercase;
                            letter-spacing: 1px;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")  # spacing

    # Explanations
    st.markdown('<div class="section-header">📋 Analysis Breakdown</div>', unsafe_allow_html=True)
    for icon, text, etype in explanations:
        st.markdown(f"""
        <div class="explanation-item explanation-{etype}">
            <span style="font-size: 1.2rem;">{icon}</span>
            <span>{text}</span>
        </div>
        """, unsafe_allow_html=True)

    # Key features table
    st.markdown("")
    st.markdown('<div class="section-header">🔬 Extracted NLP Features</div>', unsafe_allow_html=True)

    feature_labels = {
        "word_count": ("📝 Word Count", "Total words in the argument"),
        "sentence_count": ("📄 Sentence Count", "Number of sentences"),
        "avg_word_length": ("🔤 Avg Word Length", "Average characters per word"),
        "avg_sentence_length": ("📏 Avg Sentence Length", "Average words per sentence"),
        "vocabulary_richness": ("📚 Vocabulary Richness", "Unique words ratio"),
        "evidence_count": ("🔍 Evidence Keywords", "Evidence-related terms found"),
        "hedge_count": ("🌿 Hedging Words", "Uncertainty markers found"),
        "emotional_count": ("❤️ Emotional Words", "Emotional language detected"),
        "connective_count": ("🔗 Logical Connectives", "Logical linking words"),
        "citation_count": ("📖 Citation Indicators", "Source reference markers"),
        "named_entity_count": ("🏷️ Named Entities", "Proper nouns detected"),
        "numeric_count": ("🔢 Numeric Data", "Numbers and statistics"),
        "strong_markers": ("💪 Strong Markers", "Academic discourse markers"),
        "moderate_markers": ("⚖️ Moderate Markers", "Balanced discourse markers"),
        "weak_markers": ("😕 Weak Markers", "Informal discourse markers"),
    }

    feat_col1, feat_col2, feat_col3 = st.columns(3)
    feature_items = list(features.items())

    for idx, (key, value) in enumerate(feature_items):
        if key == "question_count":
            continue
        label, desc = feature_labels.get(key, (key, ""))
        col = [feat_col1, feat_col2, feat_col3][idx % 3]

        # Determine badge color
        if key in ["evidence_count", "connective_count", "citation_count", "numeric_count", "strong_markers"]:
            badge_class = "badge-positive" if value > 0 else "badge-negative"
        elif key in ["emotional_count", "weak_markers", "hedge_count"]:
            badge_class = "badge-negative" if value > 0 else "badge-positive"
        else:
            badge_class = "badge-neutral"

        with col:
            st.markdown(f"""
            <div style="padding: 0.5rem 0;">
                <span style="font-size: 0.85rem; color: rgba(255,255,255,0.7);">{label}</span>
                <span class="feature-badge {badge_class}">{value}</span>
            </div>
            """, unsafe_allow_html=True)


def render_dataset_explorer(df):
    """Render the dataset exploration tab."""
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    render_metric_cards(df)
    st.markdown("")

    # Distribution charts
    col1, col2 = st.columns(2)

    with col1:
        strength_counts = df["strength_label"].value_counts().reset_index()
        strength_counts.columns = ["Strength", "Count"]
        color_map = {"strong": "#00c875", "moderate": "#ffb74d", "weak": "#ff5252"}
        fig = px.pie(
            strength_counts, values="Count", names="Strength",
            color="Strength", color_discrete_map=color_map,
            title="Argument Strength Distribution",
            hole=0.45,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
            title_font=dict(size=16, color="white"),
            margin=dict(t=50, b=30, l=30, r=30),
            legend=dict(font=dict(size=12)),
        )
        fig.update_traces(textinfo="percent+label", textfont_size=13)
        st.plotly_chart(fig, width='stretch')

    with col2:
        topic_strength = df.groupby(["topic", "strength_label"]).size().reset_index(name="Count")
        fig = px.bar(
            topic_strength, x="topic", y="Count", color="strength_label",
            color_discrete_map=color_map,
            title="Arguments by Topic & Strength",
            barmode="group",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
            title_font=dict(size=16, color="white"),
            xaxis=dict(tickangle=-30, title=""),
            yaxis=dict(title="Count"),
            margin=dict(t=50, b=100, l=50, r=30),
            legend_title_text="Strength",
        )
        st.plotly_chart(fig, width='stretch')

    # Feature distributions
    st.markdown('<div class="section-header">🔬 Feature Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df, x="strength_label", y="word_count", color="strength_label",
            color_discrete_map=color_map,
            title="Word Count by Argument Strength",
            labels={"strength_label": "Strength", "word_count": "Word Count"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
            title_font=dict(size=16, color="white"),
            showlegend=False,
            margin=dict(t=50, b=30, l=50, r=30),
        )
        st.plotly_chart(fig, width='stretch')

    with col2:
        fig = px.box(
            df, x="strength_label", y="evidence_count", color="strength_label",
            color_discrete_map=color_map,
            title="Evidence Keywords by Argument Strength",
            labels={"strength_label": "Strength", "evidence_count": "Evidence Keywords"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
            title_font=dict(size=16, color="white"),
            showlegend=False,
            margin=dict(t=50, b=30, l=50, r=30),
        )
        st.plotly_chart(fig, width='stretch')

    # Feature correlation heatmap
    st.markdown('<div class="section-header">🌡️ Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr = df[FEATURE_COLS + ["strength_label_encoded"]].corr()
    fig = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Feature Correlations",
        aspect="auto",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="rgba(255,255,255,0.7)", size=10),
        title_font=dict(size=16, color="white"),
        margin=dict(t=50, b=30, l=30, r=30),
        height=600,
    )
    st.plotly_chart(fig, width="stretch")

    # Data table
    st.markdown('<div class="section-header">📋 Sample Data</div>', unsafe_allow_html=True)
    display_cols = ["id", "topic", "argument_text", "strength_label", "strength_score",
                    "word_count", "evidence_count", "connective_count"]
    st.dataframe(
        df[display_cols].head(20),
        width="stretch",
        height=400,
    )


def render_model_performance(analyzer):
    """Render model performance comparison tab."""
    st.markdown('<div class="section-header">🏆 Model Performance Comparison</div>', unsafe_allow_html=True)

    metrics = analyzer.train_metrics
    color_palette = ["#6c63ff", "#00d2ff", "#a18cd1"]

    # Model comparison bar chart
    model_names = list(metrics.keys())
    accuracies = [metrics[m]["accuracy"] for m in model_names]
    cv_means = [metrics[m]["cv_mean"] for m in model_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Test Accuracy",
        x=model_names, y=accuracies,
        marker_color="#6c63ff",
        text=[f"{a:.1%}" for a in accuracies],
        textposition="outside",
        textfont=dict(size=14, color="white"),
    ))
    fig.add_trace(go.Bar(
        name="Cross-Val Accuracy (5-fold)",
        x=model_names, y=cv_means,
        marker_color="#00d2ff",
        text=[f"{a:.1%}" for a in cv_means],
        textposition="outside",
        textfont=dict(size=14, color="white"),
    ))
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
        title=dict(text="Model Accuracy Comparison", font=dict(size=18, color="white")),
        yaxis=dict(range=[0, 1.15], tickformat=".0%", title="Accuracy"),
        xaxis=dict(title=""),
        legend=dict(orientation="h", y=-0.15),
        margin=dict(t=60, b=60, l=50, r=30),
        height=450,
    )
    st.plotly_chart(fig, width="stretch")

    # Per-model details
    st.markdown('<div class="section-header">📊 Detailed Classification Reports</div>', unsafe_allow_html=True)

    for model_name in model_names:
        with st.expander(f"📈 {model_name}", expanded=(model_name == analyzer.get_best_model_name())):
            m = metrics[model_name]

            col1, col2, col3 = st.columns(3)
            col1.metric("Test Accuracy", f"{m['accuracy']:.1%}")
            col2.metric("CV Mean", f"{m['cv_mean']:.1%}")
            col3.metric("CV Std", f"±{m['cv_std']:.3f}")

            # Classification report table
            report = m["report"]
            report_df = pd.DataFrame({
                "Class": ["Weak", "Moderate", "Strong"],
                "Precision": [report["Weak"]["precision"], report["Moderate"]["precision"], report["Strong"]["precision"]],
                "Recall": [report["Weak"]["recall"], report["Moderate"]["recall"], report["Strong"]["recall"]],
                "F1-Score": [report["Weak"]["f1-score"], report["Moderate"]["f1-score"], report["Strong"]["f1-score"]],
                "Support": [int(report["Weak"]["support"]), int(report["Moderate"]["support"]), int(report["Strong"]["support"])],
            })
            st.dataframe(report_df, width="stretch", hide_index=True)

            # Confusion matrix
            cm = m["confusion_matrix"]
            fig = px.imshow(
                cm, text_auto=True,
                x=["Weak", "Moderate", "Strong"],
                y=["Weak", "Moderate", "Strong"],
                color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="Actual"),
                title=f"Confusion Matrix — {model_name}",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
                title_font=dict(size=14, color="white"),
                margin=dict(t=50, b=30, l=50, r=30),
                height=350,
            )
            st.plotly_chart(fig, width='stretch')

    # Feature importance
    if analyzer.feature_importances:
        st.markdown('<div class="section-header">🎯 Feature Importance</div>', unsafe_allow_html=True)

        best_model = analyzer.get_best_model_name()
        if best_model in analyzer.feature_importances:
            imp = analyzer.feature_importances[best_model]
            imp_df = pd.DataFrame({
                "Feature": list(imp.keys()),
                "Importance": list(imp.values()),
            }).sort_values("Importance", ascending=True)

            fig = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                title=f"Feature Importance — {best_model}",
                color="Importance",
                color_continuous_scale=["#24243e", "#6c63ff", "#00d2ff"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
                title_font=dict(size=16, color="white"),
                margin=dict(t=50, b=30, l=150, r=30),
                height=500,
                showlegend=False,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, width='stretch')


def render_comparison_tool(analyzer):
    """Render the argument comparison tool."""
    st.markdown('<div class="section-header">⚖️ Compare Two Arguments</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>💡 How to use:</strong> Enter two arguments below to compare their strength side by side.
        This helps understand what makes one argument stronger than another.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Argument A")
        arg_a = st.text_area(
            "Enter first argument",
            value="AI systems making critical decisions must be regulated because algorithmic bias has been empirically shown to disproportionately affect marginalized communities, with studies confirming error rates up to 34% higher.",
            height=150,
            key="compare_a",
            label_visibility="collapsed",
        )

    with col2:
        st.markdown("#### Argument B")
        arg_b = st.text_area(
            "Enter second argument",
            value="AI should be regulated because technology is scary and everyone knows robots will take over someday.",
            height=150,
            key="compare_b",
            label_visibility="collapsed",
        )

    model_name = st.selectbox(
        "Select Model for Comparison",
        list(analyzer.models.keys()),
        key="compare_model"
    )

    if st.button("⚡ Compare Arguments", key="compare_btn", width="stretch"):
        if arg_a.strip() and arg_b.strip():
            result_a = analyzer.predict(arg_a.strip(), model_name)
            result_b = analyzer.predict(arg_b.strip(), model_name)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 📌 Argument A Result")
                render_analysis_result(result_a)

            with col2:
                st.markdown("#### 📌 Argument B Result")
                render_analysis_result(result_b)

            # Radar chart comparison
            st.markdown('<div class="section-header">📡 Feature Radar Comparison</div>', unsafe_allow_html=True)
            compare_features = ["word_count", "evidence_count", "connective_count",
                                "citation_count", "numeric_count", "vocabulary_richness",
                                "strong_markers", "emotional_count"]

            # Normalize features for radar
            max_vals = {f: max(result_a["features"].get(f, 0), result_b["features"].get(f, 0), 1)
                        for f in compare_features}
            norm_a = [result_a["features"].get(f, 0) / max_vals[f] for f in compare_features]
            norm_b = [result_b["features"].get(f, 0) / max_vals[f] for f in compare_features]

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=norm_a + [norm_a[0]],
                theta=compare_features + [compare_features[0]],
                fill="toself",
                name="Argument A",
                line_color="#6c63ff",
                fillcolor="rgba(108,99,255,0.15)",
            ))
            fig.add_trace(go.Scatterpolar(
                r=norm_b + [norm_b[0]],
                theta=compare_features + [compare_features[0]],
                fill="toself",
                name="Argument B",
                line_color="#00d2ff",
                fillcolor="rgba(0,210,255,0.15)",
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 1.1], gridcolor="rgba(255,255,255,0.1)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
                title=dict(text="Normalized Feature Comparison", font=dict(size=16, color="white")),
                margin=dict(t=60, b=30, l=80, r=80),
                height=450,
                showlegend=True,
                legend=dict(orientation="h", y=-0.1),
            )
            st.plotly_chart(fig, width='stretch')
        else:
            st.warning("Please enter both arguments to compare.")


# ─── MAIN APP ─────────────────────────────────────────────────────────────────

def main():
    """Main application entry point."""

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## 🧠 AI Debate Analyzer")
        st.markdown("---")
        
        st.markdown("### 📁 Dataset Selection")
        data_source = st.radio(
            "Choose dataset source", 
            ["Default Synthetic Dataset", "Upload Custom CSV"], 
            label_visibility="collapsed"
        )
        
        uploaded_file = None
        if data_source == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload CSV (must contain 'argument_text' & 'strength_label')", type=["csv"])
        
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_name = uploaded_file.name
        elif data_source == "Upload Custom CSV":
            st.info("👆 Please upload a CSV file to process your dataset.")
            st.stop()
        else:
            file_bytes = None
            file_name = None
            
        # Load data and model conditionally
        with st.spinner("Loading dataset and training models..."):
            df, analyzer = init_analyzer(file_bytes, file_name)
            
        if df is None:
            st.warning("Please correctly format your CSV dataset and try again.")
            st.stop()
            
        st.markdown("---")
        st.markdown("### Navigation")
        page = st.radio(
            "Go to",
            ["🎯 Analyze Argument", "📊 Dataset Explorer", "🏆 Model Performance", "⚖️ Compare Arguments"],
            label_visibility="collapsed",
        )
        st.markdown("---")

        st.markdown("### About")
        st.markdown("""
        This application uses **Natural Language Processing** and
        **Machine Learning** to analyze the strength of debate arguments.

        **Features:**
        - 🔬 16 NLP feature extraction
        - 🤖 3 ML classifiers
        - 📊 Interactive visualizations
        - ⚖️ Argument comparison tool
        - 📋 Detailed explanations
        """)

        st.markdown("---")
        st.markdown("### Model Selection")
        selected_model = st.selectbox(
            "Choose classifier",
            list(analyzer.models.keys()),
            help="Select which ML model to use for predictions",
        )
        best = analyzer.get_best_model_name()
        st.caption(f"🏆 Best model: **{best}** ({analyzer.train_metrics[best]['accuracy']:.1%} accuracy)")

    # ── Hero ──
    render_hero()

    # ── Pages ──
    if page == "🎯 Analyze Argument":
        st.markdown('<div class="section-header">🎯 Argument Strength Analyzer</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <strong>💡 Enter a debate argument below</strong> to analyze its strength.
            The system extracts 16 NLP features and classifies the argument as <strong>Strong</strong>,
            <strong>Moderate</strong>, or <strong>Weak</strong> with detailed explanations.
        </div>
        """, unsafe_allow_html=True)

        # Topic selection for sample arguments
        topic_col, sample_col = st.columns([2, 1])
        with topic_col:
            selected_topic = st.selectbox(
                "📌 Select a debate topic (optional — for sample arguments)",
                ["-- Free text --"] + list(TOPICS.keys()),
            )

        sample_text = ""
        if selected_topic != "-- Free text --":
            with sample_col:
                strength_choice = st.selectbox("Sample strength", ["strong", "moderate", "weak"])
            import random
            sample_text = random.choice(TOPICS[selected_topic][strength_choice])

        user_input = st.text_area(
            "✍️ Enter your argument",
            value=sample_text,
            height=150,
            placeholder="Type or paste a debate argument here... For example: 'AI regulation is necessary because algorithmic bias has been shown to harm marginalized communities...'",
        )

        if st.button("🚀 Analyze Argument", width="stretch", type="primary"):
            if user_input.strip():
                with st.spinner("🔍 Analyzing argument with NLP pipeline..."):
                    time.sleep(0.5)  # Brief pause for UX
                    result = analyzer.predict(user_input.strip(), selected_model)

                render_analysis_result(result)
            else:
                st.warning("⚠️ Please enter an argument to analyze.")

    elif page == "📊 Dataset Explorer":
        render_dataset_explorer(df)

    elif page == "🏆 Model Performance":
        render_model_performance(analyzer)

    elif page == "⚖️ Compare Arguments":
        render_comparison_tool(analyzer)

    # Footer
    st.markdown("""
    <div class="footer">
        🧠 AI Debate Analyzer — Argument Strength Detection | Built with Streamlit, scikit-learn & Plotly<br>
        NLP-powered analysis using 16 linguistic features across lexical, structural, and semantic dimensions
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
