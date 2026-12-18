
import streamlit as st
import torch
import soundfile as sf
import numpy as np
import tempfile
import subprocess
import os

from transformers import AutoProcessor, AutoModelForCTC

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SpeechRecon AI",
    page_icon="🎙️",
    layout="wide"
)

# -----------------------------------
# DESIGN
# -----------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg,
        #DDF2FF,
        #FFF9F0,
        #FFE1D2
    );
    color: #17365D;
}

h1, h2, h3 {
    color: #17365D;
}

.stButton button {
    background-color: #8BCDF2;
    color: #17365D;
    border-radius: 12px;
    border: none;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #F7BFA9;
    color: #17365D;
}

.result-box {
    background-color: #FFF9F0;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #F7C9B8;
    color: #17365D;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("🎙️ SpeechRecon AI")
st.subheader("Multilingual Speech Recognition System")

st.write(
    "Convert spoken audio into written text "
    "using Meta's Massively Multilingual Speech model."
)

st.info(
    "Select the language spoken in your audio. "
    "The model does not automatically detect the language."
)

# -----------------------------------
# LANGUAGE SELECTION
# -----------------------------------

languages = {
    "English": "eng",
    "Kannada": "kan",
    "Hindi": "hin",
    "Tamil": "tam",
    "Telugu": "tel",
    "Malayalam": "mal",
    "Bengali": "ben",
    "Gujarati": "guj",
    "Marathi": "mar",
    "Punjabi": "pan",
    "Urdu": "urd",
    "Arabic": "ara",
    "French": "fra",
    "German": "deu",
    "Spanish": "spa",
    "Italian": "ita",
    "Portuguese": "por",
    "Japanese": "jpn",
    "Korean": "kor",
    "Russian": "rus",
    "Dutch": "nld",
    "Swahili": "swh"
}

language_options = list(languages.keys()) + ["Other language"]

selected_language = st.selectbox(
    "Select spoken language",
    language_options
)

if selected_language == "Other language":
    language_code = st.text_input(
        "Enter the MMS language code (ISO 639-3)",
        placeholder="Example: eng"
    ).strip().lower()
else:
    language_code = languages[selected_language]

# -----------------------------------
# LOAD MMS MODEL
# -----------------------------------

MODEL_ID = "facebook/mms-1b-all"

@st.cache_resource(show_spinner=False)
def load_model(lang_code):

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
    )

    processor.tokenizer.set_target_lang(lang_code)

    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        target_lang=lang_code,
        ignore_mismatched_sizes=True
    )

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    return processor, model, device

# -----------------------------------
# AUDIO INPUT
# -----------------------------------

st.markdown("### Upload or Record Audio")

uploaded_audio = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "m4a", "ogg", "flac"]
)

recorded_audio = st.audio_input(
    "Or record your voice"
)

# -----------------------------------
# SPEECH RECOGNITION
# -----------------------------------

def transcribe_audio(audio_bytes, filename, lang_code):

    with tempfile.TemporaryDirectory() as temp_dir:

        input_path = os.path.join(
            temp_dir, filename
        )

        output_path = os.path.join(
            temp_dir, "converted.wav"
        )

        with open(input_path, "wb") as file:
            file.write(audio_bytes)

        # Convert audio to mono, 16 kHz WAV
        process = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", input_path,
                "-ac", "1",
                "-ar", "16000",
                output_path
            ],
            capture_output=True,
            text=True
        )

        if process.returncode != 0:
            raise RuntimeError(
                "Audio conversion failed: " + process.stderr[-1500:]
            )

        audio, sample_rate = sf.read(
            output_path,
            dtype="float32"
        )

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if sample_rate != 16000:
            raise ValueError(
                "Audio must be converted to 16 kHz."
            )

        processor, model, device = load_model(lang_code)

        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            logits = model(**inputs).logits

        predicted_ids = torch.argmax(
            logits,
            dim=-1
        )

        transcription = processor.batch_decode(
            predicted_ids
        )[0]

        return transcription.strip()


# -----------------------------------
# CONVERT BUTTON
# -----------------------------------

audio_file = (
    recorded_audio
    if recorded_audio is not None
    else uploaded_audio
)

if audio_file is not None:
    st.audio(audio_file)

if st.button(
    "Convert Speech to Text",
    use_container_width=True
):

    if not language_code:
        st.warning("Please select or enter a language code.")

    elif audio_file is None:
        st.warning("Please upload or record an audio file.")

    else:
        try:
            with st.spinner(
                "Loading multilingual model and processing audio. "
                "The first model download may take several minutes..."
            ):

                audio_bytes = audio_file.getvalue()

                filename = getattr(
                    audio_file,
                    "name",
                    "recording.wav"
                )

                result = transcribe_audio(
                    audio_bytes,
                    filename,
                    language_code
                )

            st.success("Speech recognition completed!")

            st.markdown("### Recognized Text")

            st.markdown(
                f'<div class="result-box">{result}</div>',
                unsafe_allow_html=True
            )

            st.download_button(
                "Download Transcript",
                data=result,
                file_name="speech_transcription.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as error:
            st.error(
                f"Recognition failed: {str(error)}"
            )

            st.info(
                "Check the language code, model availability, "
                "audio format and available memory."
            )

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.caption(
    "SpeechRecon AI | Multilingual Speech Recognition | "
    "Powered by Meta MMS"
)
