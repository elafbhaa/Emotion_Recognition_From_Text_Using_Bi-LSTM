import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

model = load_model("bilstm_model_fixed2.keras", safe_mode=False)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
with open("id_to_label.pkl", "rb") as f:
    id_to_label = pickle.load(f)

# FIX: if dict is reversed (label -> id), flip it to (id -> label)
if isinstance(list(id_to_label.keys())[0], str):
    id_to_label = {v: k for k, v in id_to_label.items()}

# CHANGED: the app must clean text the same way as training
import re
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r"[^a-z0-9\s'!?]", ' ', text)
    text = re.sub(r'([!?])', r' \1 ', text)
    return re.sub(r'\s+', ' ', text).strip()

st.set_page_config(page_title="SHEIN Emotion Detection", page_icon="✨")

# --- HEADER ---
st.markdown(
    """
    <div style="background: linear-gradient(180deg, #FFE3EC, #FFF5F7); border-radius:20px; padding:20px 15px 18px 15px; text-align:center;">
        <div style="display:flex; justify-content:space-between; color:#E91E63; font-size:11px; font-weight:bold; letter-spacing:2px;">
            <span>SHEIN</span><span>SHEIN</span>
        </div>
        <div style="font-size:32px; font-weight:800; color:#1F2A37; line-height:1.2; margin-top:8px;">Emotion Recognition from Text</div>
        <div style="font-size:22px; font-weight:600; color:#1F2A37; margin-top:5px;">Using Deep Learning</div>
        <div style="display:flex; justify-content:center; gap:35px; margin-top:18px; font-size:42px;">
            <div style="text-align:center;"><div>😢</div><div style="font-size:11px; color:#555; margin-top:4px;">Sad</div></div>
            <div style="text-align:center;"><div>😐</div><div style="font-size:11px; color:#555; margin-top:4px;">Neutral</div></div>
            <div style="text-align:center;"><div>😊</div><div style="font-size:11px; color:#555; margin-top:4px;">Happy</div></div>
            <div style="text-align:center;"><div>😍</div><div style="font-size:11px; color:#555; margin-top:4px;">Love</div></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<div style='margin-top:15px; font-size:14px;'>✍️ Write a SHEIN review below:</div>", unsafe_allow_html=True)
user_input = st.text_area("", placeholder="Type your review here...", label_visibility="collapsed")

# --- PINK BUTTON ---
st.markdown(
    """
    <style>
    div.stButton > button {
        background-color: #EC4899 !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 12px !important;
        font-weight: bold !important;
        border: none !important;
        font-size: 16px !important;
    }
    div.stButton > button:hover {
        background-color: #DB2777 !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

colors = {
    "happy": ("😊", "#FF9800"),
    "love": ("😍", "#E91E63"),
    "neutral": ("😐", "#9E9E9E"),
    "sad": ("😢", "#2196F3")
}

if st.button("Predict Emotion ✨", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter a review first!")
    else:
        seq = tokenizer.texts_to_sequences([clean_text(user_input)])
        padded = pad_sequences(seq, maxlen=120, padding="post", truncating="post")
        pred = model.predict(padded, verbose=0)[0]
        predicted_id = int(np.argmax(pred))
        label = str(id_to_label[predicted_id]).lower().strip()

        emoji, color = colors.get(label, ("😐", "#9E9E9E"))

        st.markdown(
            f"""
            <div style="text-align:center; padding:30px 20px 20px 20px; border-radius:15px; background:#F8FAFC; border:1.5px solid #D1D5DB; margin-top:15px;">
                <div style="font-size:95px; line-height:1;">{emoji}</div>
                <div style="font-size:28px; font-weight:bold; color:#94A3B8; margin-top:12px; text-transform: capitalize;">{label}</div>
               <div style="font-size:14px; color:#D1D5DB; margin-top:8px;">{pred[predicted_id]*100:.2f}%</div>
            """,
            unsafe_allow_html=True
        )

        # --- ALL PERCENTAGES - HIDDEN UNTIL CLICK ---
        with st.expander("🔍 Show All Emotions %"):
            order = np.argsort(pred)[::-1]
            for i in order:
                emo = str(id_to_label[i]).lower().strip()
                pct = pred[i] * 100
                e, c = colors.get(emo, ("😐", "#9E9E9E"))
                st.write(f"{e} **{emo}**: {pct:.2f}%")
                st.progress(float(pred[i]))

# --- FOOTER ---
st.markdown(
    """
    <div style="text-align:center; margin-top:40px; padding-top:20px; border-top:1px solid #E5E7EB;">
        <div style="font-size:12px; color:#9CA3AF;">Developed by <span style="color:#E91E63; font-weight:bold;">Elaf Bahaa Aldein ❤️</span></div>
        <div style="font-size:12px; color:#9CA3AF; margin-top:4px;">SHEIN Emotion Recognition | Using Deep Learning</div>
    </div>
    """,
    unsafe_allow_html=True
)