import os

# Hide TensorFlow's startup messages in the terminal
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import re
import pickle
import numpy as np
import streamlit as st

# Must be the first Streamlit command
st.set_page_config(page_title="SHEIN Emotion Detection", page_icon="✨")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_lstm_model.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")

# Same settings as the notebook
VOCAB_SIZE = 20000
MAX_LEN = 120
EMB_DIM = 100
ID_TO_LABEL = {0: "sad", 1: "neutral", 2: "happy"}   # LABEL_TO_ID = {'Sad':0, 'Neutral':1, 'Happy':2}


@st.cache_resource(show_spinner=False)
def load_assets():
    # TensorFlow is imported here, so the page shows before the slow import
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Input, Embedding, SpatialDropout1D, LSTM,
                                         GlobalMaxPooling1D, Dropout, Dense)

    # Rebuild the exact architecture from the notebook (build_lstm) and load only
    # the trained weights from the .keras file. This skips the model's 43 MB
    # config (the embedding matrix saved as text), so it loads fast and does not
    # depend on having the same Keras version as Colab.
    model = Sequential([
        Input(shape=(MAX_LEN,)),
        Embedding(VOCAB_SIZE, EMB_DIM, mask_zero=True),
        SpatialDropout1D(0.3),
        LSTM(128, return_sequences=True),
        LSTM(64, return_sequences=True),
        GlobalMaxPooling1D(),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(3, activation="softmax"),
    ])
    model.load_weights(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


# The app must clean text exactly the same way as training
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r"[^a-z0-9\s'!?]", ' ', text)
    text = re.sub(r'([!?])', r' \1 ', text)
    return re.sub(r'\s+', ' ', text).strip()


def to_pad(text):
    # Same as pad_sequences(..., maxlen=120, padding="post", truncating="post")
    seq = tokenizer.texts_to_sequences([clean_text(text)])[0][:MAX_LEN]
    x = np.zeros((1, MAX_LEN), dtype="int32")
    x[0, :len(seq)] = seq
    return x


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
            <div style="text-align:center;"><div>😍</div><div style="font-size:11px; color:#555; margin-top:4px;">Happy</div></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<div style='margin-top:15px; font-size:14px;'>✍️ Write a SHEIN review below:</div>", unsafe_allow_html=True)
user_input = st.text_area("Review", placeholder="Type your review here...", label_visibility="collapsed")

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
    "sad": ("😢", "#2196F3"),
    "neutral": ("😐", "#9E9E9E"),
    "happy": ("😍", "#E91E63"),
}

if st.button("Predict Emotion ✨", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter a review first!")
    else:
        try:
            with st.spinner("Loading model... (first click only)"):
                model, tokenizer = load_assets()
        except Exception as e:
            st.error(f"Could not load the model: {e}")
            st.error("Put final_lstm_model.keras and tokenizer.pkl in the same folder as app.py")
            st.stop()

        pred = model.predict(to_pad(user_input), verbose=0)[0]
        predicted_id = int(np.argmax(pred))
        label = ID_TO_LABEL[predicted_id]
        emoji, color = colors[label]

        st.markdown(
            f"""
            <div style="text-align:center; padding:30px 20px 20px 20px; border-radius:15px; background:#F8FAFC; border:1.5px solid #D1D5DB; margin-top:15px;">
                <div style="font-size:95px; line-height:1;">{emoji}</div>
                <div style="font-size:28px; font-weight:bold; color:{color}; margin-top:12px; text-transform: capitalize;">{label}</div>
                <div style="font-size:14px; color:#6B7280; margin-top:8px;">{pred[predicted_id]*100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # --- ALL PERCENTAGES - HIDDEN UNTIL CLICK ---
        with st.expander("🔍 Show All Emotions %"):
            for i in np.argsort(pred)[::-1]:
                emo = ID_TO_LABEL[int(i)]
                e, _ = colors[emo]
                st.write(f"{e} **{emo.capitalize()}**: {pred[i]*100:.2f}%")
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
