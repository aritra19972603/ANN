from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    """Load the model and preprocessors once, not on every widget change."""
    model = tf.keras.models.load_model(BASE_DIR / 'model.h5')
    with open(BASE_DIR / 'scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open(BASE_DIR / 'label_encoder_gender.pkl', 'rb') as f:
        label_encoder_gender = pickle.load(f)
    with open(BASE_DIR / 'onehotencoder_geo.pkl', 'rb') as f:
        onehotencoder_geo = pickle.load(f)
    return model, scaler, label_encoder_gender, onehotencoder_geo


model, scaler, label_encoder_gender, onehotencoder_geo = load_artifacts()

#streamlit app
st.title("Customer Churn Prediction")


#user input
geography = st.selectbox('Geography', onehotencoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92, 35)
balance = st.number_input('Balance', min_value=0.0, value=0.0)
credit_score = st.number_input('Credit Score', min_value=300, max_value=900, value=650)
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=50000.0)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# prepare input data (same column order as training)
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# one-hot encode geography
geo_encoded = onehotencoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehotencoder_geo.get_feature_names_out(['Geography']))
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# scale and predict
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled, verbose=0)
prediction_proba = prediction[0][0]

st.write(f'Churn Probability: {prediction_proba:.2f}')
if prediction_proba > 0.5:
    st.write('The customer is likely to churn.')
else:
    st.write('The customer is not likely to churn.')
