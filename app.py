import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Exam Performance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=DM+Mono&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f0c29, #302b63, #24243e);
    color: white;
}
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] .stRadio label { color: white !important; font-weight: 600; }

/* Main background */
.stApp { background: #f0f4ff; }

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 4px 20px rgba(48,43,99,0.10);
    border-left: 5px solid #302b63;
    margin-bottom: 12px;
}
.metric-card h2 { color: #302b63; font-size: 2rem; margin: 0; }
.metric-card p  { color: #888; margin: 0; font-size: 0.9rem; }

/* Prediction result */
.pred-box {
    background: linear-gradient(135deg, #302b63, #24243e);
    color: white;
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(48,43,99,0.35);
}
.pred-box h1 { font-size: 4rem; margin: 0; color: #f0e68c; }
.pred-box p  { font-size: 1.1rem; opacity: 0.85; margin: 0; }

/* Section title */
.section-title {
    font-size: 1.6rem; font-weight: 700;
    color: #302b63; border-bottom: 3px solid #302b63;
    padding-bottom: 6px; margin-bottom: 20px;
}

/* Predict button */
div.stButton > button {
    background: linear-gradient(135deg, #302b63, #24243e);
    color: white; border: none;
    border-radius: 12px; padding: 14px 40px;
    font-size: 1.1rem; font-weight: 700;
    width: 100%; cursor: pointer;
    transition: transform .15s, box-shadow .15s;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(48,43,99,0.4);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 10px; padding: 8px 20px;
    font-weight: 600; color: #302b63;
    background: #e8eaf6;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #302b63, #24243e) !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('model.pkl',    'rb') as f: model    = pickle.load(f)
    with open('encoders.pkl', 'rb') as f: encoders = pickle.load(f)
    with open('columns.pkl',  'rb') as f: cols     = pickle.load(f)
    with open('metrics.pkl',  'rb') as f: metrics  = pickle.load(f)
    return model, encoders, cols, metrics

@st.cache_data
def load_data():
    return pd.read_csv('students.csv')

model, encoders, columns, metrics = load_artifacts()
df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Exam\nPerformance")
    st.markdown("---")
    page = st.radio("Navigate", ["🏠 Home", "📊 Data Overview", "📈 Visualizations",
                                  "🤖 Predict Score", "📋 Model Info"])
    st.markdown("---")
    st.markdown("**Dataset:** 1,000 students\n\n**Model:** Linear Regression\n\n**Target:** total Score")

# ── HOME ──────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown(
    "<h1 style='color:#1e90ff;'>🎓 Student Exam Performance Predictor</h1>",
    unsafe_allow_html=True)
    st.markdown(
    "<h3 style='color:#1e90ff;'>Understand what drives student success using Machine Learning</h3>",
    unsafe_allow_html=True)
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><h2>{len(df)}</h2><p>Students</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><h2>{df['total_score'].mean():.1f}</h2><p>Avg total Score</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><h2>{metrics['r2']:.2f}</h2><p>Model R² Score</p></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><h2>{metrics['mae']:.1f}</h2><p>Mean Abs Error</p></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate through sections: Data Overview, Visualizations, Prediction, and Model Info.")

# ── DATA OVERVIEW ─────────────────────────────────────────────────────────────
elif page == "📊 Data Overview":
    st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Sample Data", "Statistics", "Missing Values"])

    with tab1:
        n = st.slider("Rows to display", 5, 50, 10)
        st.dataframe(df.head(n), use_container_width=True)

    with tab2:
        st.dataframe(df.describe().T.style.background_gradient(cmap='Blues'), use_container_width=True)

    with tab3:
        missing = df.isnull().sum().reset_index()
        missing.columns = ['Column', 'Missing Values']
        missing['Status'] = missing['Missing Values'].apply(lambda x: '✅ Clean' if x == 0 else '⚠️ Has nulls')
        st.dataframe(missing, use_container_width=True)
        st.success("✅ Dataset is clean — no missing values!")

# ── VISUALIZATIONS ────────────────────────────────────────────────────────────
elif page == "📈 Visualizations":
    st.markdown('<div class="section-title">📈 Data Visualizations</div>', unsafe_allow_html=True)

    PALETTE = ["#302b63", "#24243e", "#6c63ff", "#a29bfe", "#dfe6e9"]

    tab1, tab2, tab3, tab4 = st.tabs(["Score Distribution", "Gender Comparison",
                                       "Test Prep Impact", "Parental Education"])

    with tab1:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor('#f0f4ff')
        for ax, col, color in zip(axes, ['total_score','reading_score','writing_score'], PALETTE):
            ax.hist(df[col], bins=20, color=color, edgecolor='white', linewidth=0.5)
            ax.set_title(col.replace('_', ' ').title(), fontweight='bold', color='#302b63')
            ax.set_facecolor('#f0f4ff')
            ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor('#f0f4ff')
        for ax, col in zip(axes, ['total_score','reading_score','writing_score']):
            for i, (gender, grp) in enumerate(df.groupby('gender')):
                ax.hist(grp[col], bins=15, alpha=0.7, label=gender,
                        color=PALETTE[i], edgecolor='white')
            ax.set_title(col.replace('_', ' ').title(), fontweight='bold', color='#302b63')
            ax.set_facecolor('#f0f4ff')
            ax.spines[['top','right']].set_visible(False)
            ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('#f0f4ff')
        ax.set_facecolor('#f0f4ff')
        means = df.groupby('test_preparation_course')[['total_score','reading_score','writing_score']].mean()
        means.T.plot(kind='bar', ax=ax, color=[PALETTE[0], PALETTE[2]], edgecolor='white', width=0.6)
        ax.set_title('Average Scores by Test Preparation', fontweight='bold', color='#302b63')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(title='Test Prep')
        plt.tight_layout()
        st.pyplot(fig)

    with tab4:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#f0f4ff')
        ax.set_facecolor('#f0f4ff')
        order = df.groupby('parental_level_of_education')['total_score'].mean().sort_values().index
        means = df.groupby('parental_level_of_education')['total_score'].mean().loc[order]
        bars  = ax.barh(range(len(means)), means.values, color=PALETTE[2], edgecolor='white')
        ax.set_yticks(range(len(means)))
        ax.set_yticklabels(order, fontsize=9)
        ax.set_xlabel('Average total Score', color='#302b63')
        ax.set_title('total by Parental Education', fontweight='bold', color='#302b63')
        ax.spines[['top','right']].set_visible(False)
        for bar in bars:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    f'{bar.get_width():.1f}', va='center', fontsize=9, color='#302b63')
        plt.tight_layout()
        st.pyplot(fig)

# ── PREDICT ───────────────────────────────────────────────────────────────────
elif page == "🤖 Predict Score":
    st.markdown('<div class="section-title">🤖 Predict total Score</div>', unsafe_allow_html=True)
    st.markdown("Fill in the student details below and click **Predict** to get the estimated total score.")

    col1, col2 = st.columns(2)

    with col1:
        gender    = st.selectbox("Gender", ['male', 'female'])
        ethnicity = st.selectbox("Race/Ethnicity",
                                  ['group A','group B','group C','group D','group E'])
        parental  = st.selectbox("Parental Level of Education",
                                  ["some high school","high school","some college",
                                   "associate's degree","bachelor's degree","master's degree"])

    with col2:
        lunch     = st.radio("Lunch Type", ['standard','free/reduced'])
        test_prep = st.radio("Test Preparation Course", ['none','completed'])
        reading   = st.slider("Reading Score", 0, 100, 65)
        writing   = st.slider("Writing Score", 0, 100, 65)

    st.markdown("---")

    if st.button("🎯 Predict total Score"):
        input_data = {
            'gender': gender,
            'race_ethnicity': ethnicity,
            'parental_level_of_education': parental,
            'lunch': lunch,
            'test_preparation_course': test_prep,
            'reading_score': reading,
            'writing_score': writing
        }

        row = pd.DataFrame([input_data])
        for col in ['gender','race_ethnicity','parental_level_of_education','lunch','test_preparation_course']:
            row[col] = encoders[col].transform(row[col])
        row = row[columns]

        pred = int(np.clip(model.predict(row)[0], 0, 300))

        grade = "A" if pred >= 270 else "B" if pred >= 225 else "C" if pred >= 180 else "D" if pred >= 150 else "F"
        remark = "Excellent! 🌟" if pred >= 90 else "Good 👍" if pred >= 75 else "Average 📚" if pred >= 60 else "Needs Improvement 📝"

        st.markdown(f"""
        <div class="pred-box">
            <p>Predicted total Score</p>
            <h1>{pred}</h1>
            <p style="margin-top:10px">Grade: <strong>{grade}</strong> &nbsp;|&nbsp; {remark}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Your Reading Score", reading)
        c2.metric("Your Writing Score", writing)
        c3.metric("Predicted total Score", pred)

# ── MODEL INFO ────────────────────────────────────────────────────────────────
elif page == "📋 Model Info":
    st.markdown('<div class="section-title">📋 Model Information</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="metric-card"><h2>{metrics['r2']:.4f}</h2><p>R² Score (accuracy)</p></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="metric-card"><h2>{metrics['mae']:.2f}</h2><p>Mean Absolute Error</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><h2>{metrics['n_train']}</h2><p>Training Samples</p></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="metric-card"><h2>{metrics['n_test']}</h2><p>Testing Samples</p></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🔧 Feature Coefficients")
    coef_df = pd.DataFrame({'Feature': columns, 'Coefficient': model.coef_})
    coef_df = coef_df.sort_values('Coefficient', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#f0f4ff')
    ax.set_facecolor('#f0f4ff')
    colors = ['#302b63' if v > 0 else '#e74c3c' for v in coef_df['Coefficient']]
    ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='white')
    ax.set_title('Feature Importance (Coefficients)', fontweight='bold', color='#302b63')
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

    st.info("""
    **Algorithm:** Linear Regression\n
    **Train/Test Split:** 80% / 20%\n
    **Target Variable:** total Score\n
    **Features:** Gender, Ethnicity, Parental Education, Lunch, Test Prep, Reading Score, Writing Score
    """)
