
import streamlit as st
import torch
import tempfile
import os
from transformers import pipeline

st.set_page_config(
    page_title="SpeechRecon",
    page_icon="🎙️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #DDF2FF, #FFF9F0, #FFE1D2);
    color: #17365D;
}
h1, h2, h3, p, label {
    color: #17365D !important;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #315F85;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #55758D;
}
.stButton > button {
    background: linear-gradient(90deg, #87CEEB, #FFB38A);
    color: #17365D;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
}
.result-card {
    background: rgba(255,255,255,0.85);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #B9DFF5;
}
</style>
""", unsafe_allow_html=True)

# Load speech recognition model
@st.cache_resource
def load_model():
    device = 0 if torch.cuda.is_available() else -1

    recognizer = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=device
    )
    return recognizer

# Header
st.markdown(
    '<div class="main-title">🎙️ SpeechRecon</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Speech Recognition Using Deep Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# Language selection
st.subheader("🌐 Select Your Language")

language = st.selectbox(
    "Choose the language of your audio",
    ["English", "Kannada"]
)

language_code = {
    "English": "english",
    "Kannada": "kannada"
}

# Audio upload
st.subheader("🎧 Upload Your Audio")

uploaded_audio = st.file_uploader(
    "Choose an audio file",
    type=["wav", "mp3", "m4a"]
)

if uploaded_audio:
    st.audio(uploaded_audio)

# Audio recording
st.subheader("🎤 Record Your Voice")

recorded_audio = st.audio_input("Click to record")

# Choose audio
audio = recorded_audio if recorded_audio else uploaded_audio

st.divider()

# Recognition
st.subheader("✨ Speech Recognition")

if st.button("🚀 Convert Speech to Text", use_container_width=True):

    if audio is None:
        st.warning("Please upload or record an audio file.")

    else:
        temp_path = None

        try:
            with st.spinner("Loading AI model and recognizing speech..."):

                recognizer = load_model()

                suffix = os.path.splitext(audio.name)[1] if hasattr(audio, "name") else ".wav"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:
                    temp_file.write(audio.getvalue())
                    temp_path = temp_file.name

                result = recognizer(
                    temp_path,
                    generate_kwargs={
                        "language": language_code[language],
                        "task": "transcribe"
                    }
                )

                recognized_text = result["text"].strip()

            st.success("Speech recognition completed!")

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.subheader("📝 Recognized Text")

            st.write(recognized_text)

            st.markdown("</div>", unsafe_allow_html=True)

            st.download_button(
                "⬇️ Download Transcript",
                data=recognized_text,
                file_name="speech_transcript.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Recognition failed: {e}")
            st.info(
                "Check your internet connection and ensure "
                "FFmpeg is installed if audio decoding fails."
            )

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

st.divider()

st.caption(
    "SpeechRecon | Powered by Deep Learning | English + Kannada"
)
