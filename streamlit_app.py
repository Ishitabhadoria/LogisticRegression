import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

st.title("Insurance Prediction App")

st.write("Enter age to check if person will buy insurance")

X = np.array([[22],[25],[47],[52],[46],[56],[28],[30]])
y = np.array([0,0,1,1,1,1,0,0])
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X,y)

age = st.number_input("Enter Age", min_value=1, max_value=100, value=30)

if st.button("Predict"):
    prediction = model.predict([[age]])[0]
    probability = model.predict_proba([[age]])[0][1]

    if prediction == 1:
        st.success(f"Will Buy Insurance  (Probability: {probability:.2f})")
    else:
        st.error(f"Will NOT Buy Insurance  (Probability: {probability:.2f})")

