import streamlit as st
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page configuration
st.set_page_config("Logistic Regression App", layout="centered")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("styles.css")

# Title
st.markdown("""
<div class="card">
    <h1>Logistic Regression</h1>
    <p>Predict <b>High Tip</b> or <b>Low Tip</b> based on <b>Total Bill</b></p>
</div>
""", unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# Create Binary Target
median_tip = df["tip"].median()
df["high_tip"] = (df["tip"] >= median_tip).astype(int)

# Dataset Preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df[["total_bill", "tip", "high_tip"]].head())
st.markdown('</div>', unsafe_allow_html=True)

# Prepare the data
X = df[["total_bill"]]
y = df["high_tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Visualization
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Probability of High Tip vs Total Bill")

bill_range = np.linspace(df.total_bill.min(), df.total_bill.max(), 300).reshape(-1, 1)
bill_range_scaled = scaler.transform(bill_range)
probabilities = model.predict_proba(bill_range_scaled)[:, 1]

fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["high_tip"], alpha=0.5, label="Actual")
ax.plot(bill_range, probabilities, color="red", label="Predicted Probability")
ax.set_xlabel("Total Bill")
ax.set_ylabel("Probability of High Tip")
ax.legend()
st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# Performance
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("Accuracy", f"{accuracy:.2f}")
c2.metric("Median Tip Threshold", f"${median_tip:.2f}")

st.markdown("**Confusion Matrix**")
st.write(cm)

st.markdown('</div>', unsafe_allow_html=True)

# Model Parameters
st.markdown(f"""
<div class="card">
    <h3>Model Parameters</h3>
    <p>
    <b>Coefficient:</b> {model.coef_[0][0]:.3f}<br>
    <b>Intercept:</b> {model.intercept_[0]:.3f}
    </p>
</div>
""", unsafe_allow_html=True)

# Prediction Section
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Tip Category")

bill = st.slider(
    "Total Bill ($)",
    float(df.total_bill.min()),
    float(df.total_bill.max()),
    30.0
)

bill_scaled = scaler.transform([[bill]])
prob = model.predict_proba(bill_scaled)[0][1]
prediction = model.predict(bill_scaled)[0]

label = "High Tip 💰" if prediction == 1 else "Low Tip"

st.markdown(
    f"""
    <div class="prediction-box">
        Prediction: <b>{label}</b><br>
        Probability of High Tip: <b>{prob:.2f}</b>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)
