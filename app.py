import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf 
import pickle
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder




model = tf.keras.models.load_model('model.h5')

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)
with open('onehotencoder_geo.pkl', 'rb') as f:
    onehotencoder_geo = pickle.load(f)




#streamlit app
st.title("Customer Churn Prediction")

