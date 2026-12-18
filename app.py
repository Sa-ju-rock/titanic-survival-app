import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Would this passenger have survived?")
st.write("An interactive ML app trained on the Titanic passenger dataset using a Decision Tree classifier.")

pclass = st.selectbox("Ticket Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=30)
fare = st.slider("Fare Paid ($)", min_value=0, max_value=500, value=30)

if st.button("Predict Survival Chance"):
    try:
        model = load_model()
        sex_encoded = 1 if sex == "female" else 0
        row = pd.DataFrame([[pclass, sex_encoded, age, fare]], columns=FEATURES)
        
        chance = model.predict_proba(row)[0][1]
        st.metric("Estimated Chance of Survival", f"{chance:.0%}")
        
        if chance >= 0.5:
            st.success("Likely to survive based on historical patterns.")
        else:
            st.warning("Unlikely to survive based on historical patterns.")
            
        st.caption("Disclaimer: This is an educational machine learning exercise describing a historical dataset, not real-world advice.")
    except FileNotFoundError:
        st.error("The model file ('model.joblib') is missing. Please train and upload it first.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
