import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# ---------------- LOAD DATA ----------------

df = pd.read_csv("dataset.csv")
df.columns = df.columns.str.strip()

# Convert symptoms to lowercase
df["symptoms"] = df["symptoms"].str.lower()

# Create list of all unique symptoms
all_symptoms = set()

for symptoms in df["symptoms"]:
    for symptom in symptoms.split(","):
        all_symptoms.add(symptom.strip())

all_symptoms = sorted(list(all_symptoms))

# Create binary columns for each symptom
for symptom in all_symptoms:
    df[symptom] = df["symptoms"].apply(lambda x: 1 if symptom in x else 0)

# Features and target
X = df[all_symptoms]
y = df["disease"]

# Encode disease names
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train model
model = DecisionTreeClassifier()
model.fit(X, y_encoded)

# ---------------- STREAMLIT UI ----------------

st.title("🩺 Disease Prediction System")

st.write("### Select your symptoms:")

user_input = []

for symptom in all_symptoms:
    selected = st.checkbox(symptom)
    user_input.append(1 if selected else 0)

if st.button("Predict Disease"):

    prediction = model.predict([user_input])
    predicted_disease = le.inverse_transform(prediction)[0]

    st.success(f"Predicted Disease: {predicted_disease}")

    # Get extra details
    disease_row = df[df["disease"] == predicted_disease].iloc[0]

    st.info(f"Suggested Cure: {disease_row['cures']}")
    st.info(f"Recommended Doctor: {disease_row['doctor']}")
    st.warning(f"Risk Level: {disease_row['risk level']}")