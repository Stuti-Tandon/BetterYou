from pathlib import Path
import html
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from rules import build_daily_plan

# ============================================================
# BetterYou — pastel lavender productivity check-in interface
# The model must be trained using these six input features.
# ============================================================

st.set_page_config(
    page_title="BetterYou | Small steps, big difference",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "models" / "betteryou_model.joblib"
METRICS_PATH = Path(__file__).parent / "models" / "training_metrics.json"
FEATURES = [
    "sleep_hours",
    "mood_score",
    "steps",
    "exercise_minutes",
    "caffeine_mg",
    "screen_time_hours",
]

# ---------------------------- Styling ----------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,700;1,600&display=swap');

    :root {
      --lavender-bg: #f7f3ff;
      --lavender-panel: #eee7ff;
      --lavender-soft: #f4efff;
      --lavender-mid: #d9caff;
      --purple: #8054d6;
      --purple-dark: #43266f;
      --ink: #30234d;
      --muted: #776b8d;
      --mint: #e8f5ef;
      --mint-strong: #2f8b70;
      --peach: #fff0e8;
      --line: #e7def8;
      --white: #fffdfd;
    }

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: linear-gradient(135deg, #f8f5ff 0%, #f5f0ff 48%, #fff9fb 100%); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(248,245,255,0.88); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #eee7ff 0%, #f5efff 58%, #e9e1ff 100%); border-right: 1px solid #ded2fa; }
    [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
    .block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--purple-dark) !important; letter-spacing: -0.035em; }
    p, label, .stMarkdown { color: var(--ink); }

    .brand { text-align:center; padding: 0.6rem 0.3rem 1.1rem; }
    .brand-mark { font-size: 2.55rem; line-height:1.2; }
    .brand-name { font-size: 1.85rem; font-weight: 800; letter-spacing:-0.06em; color:#342052; }
    .brand-name span { color: var(--purple); }
    .brand-tagline { color:#5f507b; font-family:'Playfair Display',serif; font-style:italic; font-size:1rem; line-height:1.45; margin-top:.55rem; }
    .side-note { text-align:center; color:#6c5a91; font-family:'Playfair Display',serif; font-style:italic; font-size:1.05rem; line-height:1.5; padding:1rem .2rem .3rem; }

    .hero-title { font-family:'Playfair Display',serif; font-size:2.55rem; font-weight:700; color:#39235e; line-height:1.13; margin:0 0 .45rem; }
    .hero-sub { color:#77698e; font-size:1.05rem; margin-bottom:1.4rem; }
    .eyebrow { color:#8966cb; font-size:.77rem; font-weight:800; text-transform:uppercase; letter-spacing:.12em; }
    .panel { background:rgba(255,253,255,.92); border:1px solid var(--line); border-radius:24px; padding:1.35rem 1.45rem; box-shadow:0 8px 28px rgba(79,51,127,.07); margin-bottom:1rem; }
    .panel-lavender { background:linear-gradient(135deg,#f0eaff,#faf7ff); }
    .panel-mint { background:linear-gradient(135deg,#e7f5ee,#f5fbf7); border-color:#d5ebdf; }
    .panel-peach { background:linear-gradient(135deg,#fff0e8,#fff8f3); border-color:#f8dfd1; }
    .section-title { font-size:1.25rem; font-weight:800; color:#3f2b66; margin:.1rem 0 .2rem; }
    .section-sub { color:#7b708d; font-size:.92rem; }
    .small-label { color:#76688d; font-size:.82rem; font-weight:700; }
    .score { font-size:3.35rem; font-weight:800; color:#7950cf; letter-spacing:-.06em; line-height:1.05; }
    .score-denom { color:#6f6384; font-size:1.25rem; font-weight:700; }
    .tip-title { color:#4d3478; font-weight:800; font-size:1.02rem; }
    .tip-text { color:#625777; line-height:1.5; font-size:.94rem; }
    .plan-heading { color:#49336f; font-weight:800; font-size:1.05rem; margin-bottom:.45rem; }
    .plan-item { color:#4e4562; font-size:.91rem; line-height:1.4; margin:.45rem 0; }
    .step-card { background:#edf7f1; border:1px solid #d8ebdf; border-radius:18px; padding:1rem 1.1rem; margin-top:.65rem; }
    .step-title { color:#276d59; font-size:1.05rem; font-weight:800; }
    .step-copy { color:#345f53; font-size:1rem; font-weight:600; margin-top:.25rem; }
    .footnote { color:#81768f; font-size:.78rem; line-height:1.45; }
    .metric-card { background:#fff; border:1px solid #e9e0f8; border-radius:17px; padding:1rem; text-align:center; }
    .metric-val { font-size:1.65rem; font-weight:800; color:#7950cf; letter-spacing:-.03em; }
    .metric-lbl { font-size:.82rem; font-weight:700; color:#76688d; margin-top:.2rem; }
    div[data-testid="stForm"] { border:0; padding:0; }

    /* Fix '?' help tooltip popovers (readable dark purple text on soft white/lavender card) */
    div[data-baseweb="tooltip"],
    div[data-baseweb="tooltip"] > div,
    div[role="tooltip"],
    div[role="tooltip"] > div,
    [data-testid="stTooltipContent"] {
      background-color: #ffffff !important;
      color: #3b1f66 !important;
      -webkit-text-fill-color: #3b1f66 !important;
      border: 1px solid #cfc0f0 !important;
      border-radius: 12px !important;
      box-shadow: 0 8px 22px rgba(79, 51, 127, 0.16) !important;
      font-size: 0.86rem !important;
      font-weight: 500 !important;
      line-height: 1.45 !important;
    }
    div[data-baseweb="tooltip"] *,
    div[role="tooltip"] *,
    [data-testid="stTooltipContent"] * {
      color: #3b1f66 !important;
      -webkit-text-fill-color: #3b1f66 !important;
      background-color: transparent !important;
    }
    [data-testid="stTooltipHoverTarget"] svg,
    [data-testid="stTooltipIcon"] svg {
      color: #7850cf !important;
      fill: #7850cf !important;
      opacity: 1 !important;
    }

    /* Dark purple values inside input boxes & slider */
    div[data-testid="stNumberInput"] [data-baseweb="input"],
    div[data-testid="stNumberInput"] [data-baseweb="base-input"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
      border-radius: 12px !important;
      border-color: #cfc0f0 !important;
      background-color: #ffffff !important;
    }
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
      color: #3b1f66 !important;
      -webkit-text-fill-color: #3b1f66 !important;
      caret-color: #3b1f66 !important;
      background-color: #ffffff !important;
      font-weight: 700 !important;
      opacity: 1 !important;
    }
    div[data-testid="stNumberInput"] button {
      background-color: #f4efff !important;
      color: #3b1f66 !important;
      border-color: #dfd4f5 !important;
    }
    div[data-testid="stNumberInput"] button svg {
      fill: #3b1f66 !important;
      color: #3b1f66 !important;
    }
    div[data-testid="stNumberInput"] button:hover {
      background-color: #e6dcff !important;
    }
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"] {
      color: #3b1f66 !important;
      font-weight: 700 !important;
    }

    /* Main action button */
    .stButton > button, .stFormSubmitButton > button { border:0; border-radius:15px; background:linear-gradient(100deg,#956ee5,#7850cf); color:white; font-weight:800; min-height:3.15rem; box-shadow:0 7px 16px rgba(119,79,205,.2); }
    .stButton > button:hover, .stFormSubmitButton > button:hover { border:0; color:white; background:linear-gradient(100deg,#805bd4,#6842bd); }

    /* Sidebar clickable page links (no round radio buttons) */
    [data-testid="stSidebar"] .stButton > button {
      justify-content: flex-start !important;
      text-align: left !important;
      padding: 0.72rem 1rem !important;
      border-radius: 14px !important;
      min-height: 2.85rem !important;
      font-size: 0.98rem !important;
      margin-bottom: 0.2rem !important;
      transition: all 0.18s ease !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"],
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
      background: linear-gradient(100deg, #956ee5, #7850cf) !important;
      color: #ffffff !important;
      border: 0 !important;
      font-weight: 700 !important;
      box-shadow: 0 7px 16px rgba(119, 79, 205, 0.22) !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p,
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] p {
      color: #ffffff !important;
      font-weight: 700 !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"],
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"] {
      background: transparent !important;
      color: #3b1f66 !important;
      border: 1px solid transparent !important;
      font-weight: 600 !important;
      box-shadow: none !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] p,
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"] p {
      color: #3b1f66 !important;
      font-weight: 600 !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"]:hover {
      background: rgba(128, 84, 214, 0.12) !important;
      border-color: rgba(128, 84, 214, 0.22) !important;
    }
    hr { border-color:#e9e0f8; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- Model & metrics loading ----------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, "Model file not found. Run `python train_model.py` first."
    try:
        loaded = joblib.load(MODEL_PATH)
        expected = getattr(loaded, "n_features_in_", None)
        if expected is not None and expected != len(FEATURES):
            return (
                None,
                f"This model expects {expected} input features; BetterYou UI supplies "
                f"{len(FEATURES)}. Retrain the model using the six selected features.",
            )
        return loaded, None
    except Exception as exc:
        return None, f"Could not load model: {exc}"


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


model, model_error = load_model()
training_metrics = load_metrics()

# ---------------------------- Recommendation logic ----------------------------

def get_feature_importance(estimator):
    """Return feature importance only when the loaded model exposes it safely."""
    candidate = estimator
    if hasattr(candidate, "named_steps"):
        for _, step in reversed(list(candidate.named_steps.items())):
            if hasattr(step, "feature_importances_"):
                candidate = step
                break
    if hasattr(candidate, "feature_importances_"):
        values = np.asarray(candidate.feature_importances_, dtype=float)
        if len(values) == len(FEATURES):
            return sorted(zip(FEATURES, values), key=lambda x: x[1], reverse=True)
    return None


def friendly_feature_name(name):
    return {
        "sleep_hours": "Sleep",
        "mood_score": "Mood score",
        "steps": "Daily steps",
        "exercise_minutes": "Exercise",
        "caffeine_mg": "Caffeine intake",
        "screen_time_hours": "Screen time",
    }.get(name, name.replace("_", " ").title())

# ---------------------------- Sidebar ----------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">🌿</div>
          <div class="brand-name">Better<span>You</span></div>
          <div class="brand-tagline">One day. One habit.<br>One step at a time.</div>
        </div>
        <hr>
        """,
        unsafe_allow_html=True,
    )
    if "page" not in st.session_state:
        st.session_state["page"] = "My Day"

    for nav_key, nav_label in [
        ("My Day", "🏡  My Day"),
        ("My Insights", "▥  My Insights"),
        ("About the Model", "ⓘ  About the Model"),
    ]:
        is_active = st.session_state["page"] == nav_key
        if st.button(
            nav_label,
            key=f"nav_{nav_key}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["page"] = nav_key
            st.rerun()

    page = st.session_state["page"]
    st.markdown(
        """
        <div style="height:2.5rem"></div>
        <div style="text-align:center;font-size:3rem">🧘</div>
        <div class="side-note">A healthier mind.<br>A happier you. ♡</div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------- Page: My Day ----------------------------

if page == "My Day":
    st.markdown('<div class="hero-title">A little progress, every day. ♡</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Check in with your habits to understand your day.</div>', unsafe_allow_html=True)

    left, right = st.columns([1.55, 0.85], gap="large")
    with left:
        st.markdown(
            '<div class="panel panel-lavender">'
            '<div class="eyebrow">Your daily check-in</div>'
            '<div class="section-title">Tell us about your day</div>'
            '<div class="section-sub">A few details help BetterYou understand your daily patterns.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        with st.form("daily_checkin", clear_on_submit=False):
            c1, c2 = st.columns(2, gap="large")
            with c1:
                sleep_hours = st.number_input(
                    "🛏️  Sleep hours", min_value=1.5, max_value=12.0, value=7.0, step=0.5,
                    help="Total sleep in the last night."
                )
                steps = st.number_input("👣  Steps", min_value=0, max_value=42000, value=6000, step=500)
                caffeine_mg = st.number_input(
                    "☕  Caffeine intake (mg)", min_value=0, max_value=800, value=150, step=25,
                    help="Approximate total caffeine for the day."
                )
            with c2:
                mood_score = st.slider(
                    "😊  Mood score", min_value=1, max_value=10, value=7,
                    help="Your self-reported mood, from 1 (low) to 10 (great)."
                )
                exercise_minutes = st.number_input("🏃  Exercise minutes", min_value=0, max_value=140, value=30, step=5)
                screen_time_hours = st.number_input("💻  Screen time (hours)", min_value=0.0, max_value=17.0, value=4.0, step=0.5)
            submitted = st.form_submit_button("✨  Predict My Productivity  →", use_container_width=True)

        if submitted:
            values = {
                "sleep_hours": float(sleep_hours),
                "mood_score": int(mood_score),
                "steps": int(steps),
                "exercise_minutes": int(exercise_minutes),
                "caffeine_mg": int(caffeine_mg),
                "screen_time_hours": float(screen_time_hours),
            }
            st.session_state["checkin_values"] = values
            st.session_state["daily_plan"] = build_daily_plan(values)
            if model is not None:
                try:
                    input_df = pd.DataFrame([values], columns=FEATURES)
                    prediction = float(np.asarray(model.predict(input_df)).ravel()[0])
                    st.session_state["prediction"] = float(np.clip(prediction, 1, 10))
                    st.session_state["prediction_error"] = None
                except Exception as exc:
                    st.session_state["prediction"] = None
                    st.session_state["prediction_error"] = str(exc)
            else:
                st.session_state["prediction"] = None
                st.session_state["prediction_error"] = model_error
            st.session_state["submitted"] = True

        st.markdown(
            '<div class="panel panel-lavender">'
            '<div class="tip-title">💡 BetterYou reminder</div>'
            '<div class="tip-text">Small, consistent changes can support better daily routines. '
            'Start with one habit you can realistically improve.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with right:
        if st.session_state.get("submitted"):
            prediction = st.session_state.get("prediction")
            if prediction is not None:
                plan = st.session_state.get("daily_plan") or {}
                priority_text = html.escape(plan.get("priority", "Keep going — small steps matter."))
                st.markdown(
                    f'<div class="panel panel-mint" style="min-height:300px">'
                    f'<div class="eyebrow" style="color:#39866e">Your productivity estimate</div>'
                    f'<div class="score" style="margin-top:.6rem">{prediction:.1f}'
                    f'<span class="score-denom"> / 10</span></div>'
                    f'<div class="section-sub">Estimated daily productivity rating</div>'
                    f'<hr>'
                    f'<div class="step-card">'
                    f'<div class="step-title">🎯 Suggested focus</div>'
                    f'<div class="step-copy">{priority_text}</div>'
                    f'</div>'
                    f'<div class="section-sub" style="margin-top:.85rem">'
                    f'Open <b>My Insights</b> in the sidebar for your full Morning, Afternoon &amp; Evening plan.'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    "Your check-in and daily plan are ready, but the prediction model is not available or is incompatible. "
                    + str(st.session_state.get("prediction_error") or "")
                )
        else:
            st.markdown(
                '<div class="panel panel-mint" style="min-height:300px">'
                '<div class="eyebrow" style="color:#39866e">Your productivity estimate</div>'
                '<div class="section-title">A clearer picture of your day</div>'
                '<div style="font-size:4rem;text-align:center;margin:1.4rem 0">🌱</div>'
                '<div class="section-sub" style="text-align:center">'
                'Your estimate will appear here after your check-in.'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

# ---------------------------- Page: My Insights ----------------------------

elif page == "My Insights":
    st.markdown('<div class="hero-title">Your BetterYou Daily Plan ♡</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Small, practical actions to help you move forward.</div>', unsafe_allow_html=True)

    values = st.session_state.get("checkin_values")
    plan = st.session_state.get("daily_plan")
    prediction = st.session_state.get("prediction")

    if not values or not plan:
        st.markdown(
            '<div class="panel panel-lavender">'
            '<div class="section-title">Your plan is waiting for you 🌷</div>'
            '<div class="section-sub">Complete your daily check-in on the My Day page to see your '
            'productivity estimate and action plan here.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        a, b = st.columns([1, 1.2], gap="large")
        with a:
            if prediction is not None:
                score_html = (
                    f'<div class="score">{prediction:.1f}<span class="score-denom"> / 10</span></div>'
                    f'<div class="section-sub">Estimated rating from your check-in</div>'
                )
            else:
                score_html = (
                    '<div class="section-title">Prediction unavailable</div>'
                    '<div class="section-sub">Your daily plan is still available. '
                    'Connect a compatible six-feature model to show the estimate.</div>'
                )
            st.markdown(
                f'<div class="panel panel-lavender">'
                f'<div class="eyebrow">Your productivity estimate</div>'
                f'{score_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        with b:
            st.markdown(
                f'<div class="panel panel-mint">'
                f'<div class="eyebrow" style="color:#39866e">Your focus for today</div>'
                f'<div class="section-title">One small step</div>'
                f'<div class="step-card">'
                f'<div class="step-title">🎯 Make this your priority</div>'
                f'<div class="step-copy">{html.escape(plan["priority"])}</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="panel">'
            '<div class="section-title">🗓️ Your daily plan</div>'
            '<div class="section-sub">A simple, flexible routine based on your check-in.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3, gap="medium")
        for col, title, emoji, items, tint in [
            (cols[0], "Morning", "🌅", plan["morning"], "#f2eaff"),
            (cols[1], "Afternoon", "☀️", plan["afternoon"], "#eaf5ef"),
            (cols[2], "Evening", "🌙", plan["evening"], "#fff0ed"),
        ]:
            with col:
                items_html = "".join(
                    f'<div class="plan-item">☑️ &nbsp;{html.escape(item)}</div>' for item in items
                )
                st.markdown(
                    f'<div class="panel" style="min-height:220px;background:{tint}">'
                    f'<div class="plan-heading">{emoji} {title}</div>'
                    f'{items_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="panel panel-lavender">'
            '<div class="tip-title">💜 Why these suggestions?</div>'
            '<div class="tip-text">BetterYou uses simple, transparent rules to turn your check-in into '
            'practical suggestions. These are general habit prompts, not medical advice or guaranteed '
            'ways to increase productivity.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

# ---------------------------- Page: About the Model ----------------------------

else:
    st.markdown('<div class="hero-title">About BetterYou 💜</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Understand what the model does and how to interpret its output.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel panel-lavender">'
        '<div class="section-title">What is BetterYou?</div>'
        '<div class="section-sub">BetterYou is an educational machine-learning project that estimates a '
        'daily productivity rating from six lifestyle and behavioural inputs. It is designed to help users '
        'reflect on their routines and identify small actions they may want to try.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            '<div class="panel">'
            '<div class="section-title">🧠 Machine-learning component</div>'
            '<div class="tip-text">The trained Random Forest regression model (an average of many decision trees) predicts a productivity rating '
            'from 1 to 10 using sleep, mood, steps, exercise, caffeine and screen time. The prediction is an '
            'estimate, not a certainty.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="panel panel-mint">'
            '<div class="section-title">🌱 Recommendation component</div>'
            '<div class="tip-text">The daily plan is generated using predefined rules based on the check-in '
            'values. The recommendations are not generated or learned by the ML model.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    if training_metrics:
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        cards = [
            (m1, f'{training_metrics["holdout_test_mae"]:.3f}', "Held-Out Test MAE"),
            (m2, f'{training_metrics["holdout_test_r2"]:.3f}', "Held-Out Test R²"),
            (m3, f'{training_metrics["n_trees"]}', "Trees in the Forest"),
            (m4, f'{training_metrics["dummy_baseline_test_mae"]:.3f}', "Mean Baseline MAE"),
        ]
        for col, val, lbl in cards:
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{val}</div>'
                    f'<div class="metric-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True,
                )
        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel">'
        '<div class="section-title">Important limitations</div>'
        '<div class="tip-text">'
        '• Predictive feature importance does not prove that a factor causes productivity to change.<br>'
        '• The mood-score timing in the dataset should be verified; if it is recorded after the productivity outcome, it may introduce target leakage.<br>'
        '• Recommendations are general prompts and may not suit every person.<br>'
        '• A prediction is guidance for reflection, not a measure of personal worth or a guarantee of performance.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    importance = get_feature_importance(model) if model is not None else None
    if importance:
        st.markdown(
            '<div class="panel">'
            '<div class="section-title">Model feature importance</div>'
            '<div class="section-sub">Shown from the loaded six-feature Random Forest model. '
            'Importance is predictive, not causal.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        for feature, value in importance:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;margin:.55rem 0 .2rem">'
                f'<b>{friendly_feature_name(feature)}</b><span>{value:.1%}</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(float(np.clip(value, 0, 1)))
    else:
        st.info("Feature-importance values will appear here if the connected model provides six matching feature-importance values.")

    if model is None:
        st.warning("No compatible model is currently loaded. Place a six-feature trained model at `models/betteryou_model.joblib` to enable predictions.")

st.markdown(
    '<div class="footnote" style="text-align:center;margin-top:1.5rem">'
    'BetterYou · One day. One habit. One step at a time. &nbsp;|&nbsp; '
    'Educational productivity estimate — not a measure of personal worth.'
    '</div>',
    unsafe_allow_html=True,
)
