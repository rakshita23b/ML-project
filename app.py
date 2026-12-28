import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Productivity Predictor",
    page_icon="📱",
    layout="wide"
)

# ---------------- LOAD CSS ----------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("sleep_mobile_stress_dataset_15000.csv")

# ---------------- PRODUCTIVITY SCORE ----------------
df['productivity_score'] = (
    df['sleep_duration_hours'] * 10 +
    df['sleep_quality_score'] * 5 +
    df['physical_activity_minutes'] * 0.1
    -
    df['daily_screen_time_hours'] * 5
    -
    df['stress_level'] * 4
    -
    df['mental_fatigue_score'] * 3
)

# ---------------- FEATURES ----------------
'''X = df[['daily_screen_time_hours',
        'sleep_duration_hours',
        'caffeine_intake_cups',
        'physical_activity_minutes'
        ]]'''

# ---------------- FEATURES ----------------
X = df[['age',
        'daily_screen_time_hours',
        'sleep_duration_hours',
        'stress_level',
        'caffeine_intake_cups',
        'physical_activity_minutes']]

y = df['productivity_score']

# ---------------- TRAIN MODEL ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- TITLE ----------------
st.markdown("""
<h1>
📱 Productivity <span class="gradient-text">Predictor</span>
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<div class="subtitle">
Predict your productivity using lifestyle habits
</div>
""", unsafe_allow_html=True)

# ---------------- MAIN CARD ----------------


left, right = st.columns([2,1])

# ---------------- LEFT SIDE ----------------
with left:

    screen_time = st.slider(
        "📱 Daily Screen Time (Hours)",
        0.0, 12.0, 5.0
    )

    sleep_duration = st.slider(
        "😴 Sleep Duration (Hours)",
        0.0, 12.0, 7.0
    )

    caffeine = st.slider(
        "☕ Caffeine Intake (Cups)",
        0, 10, 2
    )

    physical_activity = st.slider(
        "🏃 Physical Activity (Minutes)",
        0, 180, 30
    )

    age = st.slider(
    "Age",
    15,
    70,
    22
    )

stress_level = st.slider(
    "Stress Level",
    1,
    10,
    5
    )

predict = st.button("🚀 Predict Productivity")

# ---------------- RIGHT SIDE ----------------
with right:

    st.image(
        "image.png",
        use_container_width=True
    )

    st.markdown("""
    <div class="info-box">
    Small habits,<br>
    <span class="gradient-text">
    Big productivity.
    </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if predict:

    '''input_data = [[
        screen_time,
        sleep_duration,
        caffeine,
        physical_activity
    ]]'''

    '''input_data = [[age,
                        screen_time,
                        sleep_duration,
                        stress_level,
                        caffeine,
                        physical_activity]]'''
    
    input_data = pd.DataFrame([[
    age,
    screen_time,
    sleep_duration,
    stress_level,
    caffeine,
    physical_activity
]], columns=[
    'age',
    'daily_screen_time_hours',
    'sleep_duration_hours',
    'stress_level',
    'caffeine_intake_cups',
    'physical_activity_minutes'
])

    prediction = model.predict(input_data)

    min_score = df['productivity_score'].min()
    max_score = df['productivity_score'].max()

    normalized_score = (
        (prediction[0] - min_score)
        / (max_score - min_score)
    ) * 99 + 1

    normalized_score = max(1, min(100, normalized_score))

    st.markdown(f"""
    <div class="result-box">

    <div class="score-label">
    Predicted Productivity Score
    </div>

    <div class="score">
    {normalized_score:.2f} / 100
    </div>

    </div>
    """, unsafe_allow_html=True)

    if normalized_score >= 80:
        msg = "🔥 Excellent Productivity!"

    elif normalized_score >= 60:
        msg = "✅ Good Productivity!"

    elif normalized_score >= 40:
        msg = "⚠ Average Productivity"

    else:
        msg = "❌ Low Productivity"

    st.markdown(f"""
    <div class="info-box">
    {msg}
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer-box">
💡 Good sleep, less screen time, and an active lifestyle lead to better productivity.
</div>
""", unsafe_allow_html=True)