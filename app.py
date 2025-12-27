import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import os

st.set_page_config(
    page_title="News Summarization",
    page_icon="📰",
    layout="wide"
)

st.title("📰 News Summarization: T5 vs PEGASUS")
st.markdown("**Suvidha Foundation ML Internship Project**")

# Model paths (relative to repo root)
T5_PATH = "./models/t5_model"
PEGASUS_PATH = "./models/pegasus_model"

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Check if models exist locally
    if os.path.exists(T5_PATH) and os.path.exists(PEGASUS_PATH):
        st.info("Loading fine-tuned models from local files...")
        t5_model = AutoModelForSeq2SeqLM.from_pretrained(T5_PATH).to(device)
        t5_tokenizer = AutoTokenizer.from_pretrained(T5_PATH)
        
        pegasus_model = AutoModelForSeq2SeqLM.from_pretrained(PEGASUS_PATH).to(device)
        pegasus_tokenizer = AutoTokenizer.from_pretrained(PEGASUS_PATH)
    else:
        st.warning("⚠️ Fine-tuned models not found. Using base models from Hugging Face...")
        t5_model = AutoModelForSeq2SeqLM.from_pretrained("t5-small").to(device)
        t5_tokenizer = AutoTokenizer.from_pretrained("t5-small")
        
        pegasus_model = AutoModelForSeq2SeqLM.from_pretrained(
            "google/pegasus-cnn_dailymail"
        ).to(device)
        pegasus_tokenizer = AutoTokenizer.from_pretrained(
            "google/pegasus-cnn_dailymail"
        )
    
    return t5_model, t5_tokenizer, pegasus_model, pegasus_tokenizer, device

with st.spinner("Loading models..."):
    t5_model, t5_tokenizer, pegasus_model, pegasus_tokenizer, device = load_models()

st.success(f"✓ Models loaded on: {device.upper()}")

# Sidebar
st.sidebar.header("⚙️ Settings")
max_length = st.sidebar.slider("Summary Max Length", 50, 200, 128, 10)
num_beams = st.sidebar.slider("Beam Search", 2, 8, 4, 1)

# st.sidebar.markdown("---")
# st.sidebar.markdown("### 📊 Performance")
# st.sidebar.markdown("""
# **CNN/DailyMail:**
# - T5: 33.26 | PEGASUS: 38.87

# **Indian News:**
# - T5: 38.73 | PEGASUS: 36.16

# *(ROUGE-1 scores)*
# """)

# Main input
article_text = st.text_area(
    "📝 Enter Article Text:",
    height=200,
    placeholder="Paste news article here..."
)

# # Sample articles
# with st.expander("📋 Try Sample Articles"):
#     if st.button("Chandrayaan-4 Launch"):
#         article_text = "India successfully launched Chandrayaan-4, aiming to study the lunar surface and uncover its secrets."
#     if st.button("Digital India 2.0"):
#         article_text = "The Prime Minister unveiled the Digital India 2.0 initiative to promote innovation and technology adoption."
#     if st.button("GDP Rebound"):
#         article_text = "India's GDP showed a rebound in the first quarter of 2021, signaling recovery from the pandemic-induced recession."

# Generate button
if st.button("🚀 Generate Summaries", type="primary"):
    if not article_text.strip():
        st.warning("⚠️ Please enter text first!")
    else:
        # T5
        with st.spinner("Generating T5 summary..."):
            inputs = t5_tokenizer(
                "summarize: " + article_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(device)
            
            outputs = t5_model.generate(
                inputs["input_ids"],
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
            t5_summary = t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # PEGASUS
        with st.spinner("Generating PEGASUS summary..."):
            inputs = pegasus_tokenizer(
                article_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(device)
            
            outputs = pegasus_model.generate(
                inputs["input_ids"],
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
            pegasus_summary = pegasus_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Display
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔵 T5-small")
            st.info(t5_summary)
            st.caption(f"{len(t5_summary.split())} words")
        
        with col2:
            st.markdown("#### 🟢 PEGASUS")
            st.success(pegasus_summary)
            st.caption(f"{len(pegasus_summary.split())} words")

st.markdown("---")
