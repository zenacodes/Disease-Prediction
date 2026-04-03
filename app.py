import streamlit as st
import pickle
import numpy as np


with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


st.title("🏥 Cancer Detection AI")
st.write("Move sliders and click Predict!")
st.markdown("---")


radius = st.slider("Cell Radius", 6.0, 28.0, 14.0)
texture = st.slider("Cell Texture", 9.0, 40.0, 19.0)
perimeter = st.slider("Cell Perimeter", 43.0, 190.0, 91.0)
area = st.slider("Cell Area", 143.0, 2510.0, 654.0)
smoothness = st.slider("Cell Smoothness", 0.05, 0.17, 0.09)


st.markdown("---")


if st.button("🔍 PREDICT"):
    input_data = np.zeros((1, 30))
    input_data[0][0] = radius
    input_data[0][1] = texture
    input_data[0][2] = perimeter
    input_data[0][3] = area
    input_data[0][4] = smoothness
    
    result = model.predict(input_data)[0]
    confidence = model.predict_proba(input_data)[0]
    
    if result == 0:
        st.error(f"🔴 MALIGNANT — {confidence[0]*100:.1f}% confident")
    else:
        st.success(f"🟢 BENIGN — {confidence[1]*100:.1f}% confident")
    
    st.warning("⚠️ Always confirm with a real doctor!")