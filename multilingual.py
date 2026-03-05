import pandas as pd
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

# =====================================================
# LOAD DATASET
# =====================================================

@st.cache_data
def load_data():

    data = pd.read_excel(
        "C:/Users/MOHIT/Desktop/python/agro_multilingual_full_features_30000.xlsx"
    )

    data.columns = data.columns.str.lower()

    # Build multilingual dataset
    en = pd.DataFrame({
        "crop": data["crop"],
        "region": data["region"],
        "soil_type": data["soil_type"],
        "season": data["season"],
        "category": data["category"],
        "question": data["question_en"],
        "answer": data["answer_en"],
        "language": "English"
    })

    hi = pd.DataFrame({
        "crop": data["crop"],
        "region": data["region"],
        "soil_type": data["soil_type"],
        "season": data["season"],
        "category": data["category"],
        "question": data["question_hi"],
        "answer": data["answer_hi"],
        "language": "Hindi"
    })

    te = pd.DataFrame({
        "crop": data["crop"],
        "region": data["region"],
        "soil_type": data["soil_type"],
        "season": data["season"],
        "category": data["category"],
        "question": data["question_te"],
        "answer": data["answer_te"],
        "language": "Telugu"
    })

    merged = pd.concat([en, hi, te], ignore_index=True)

    merged["question"] = merged["question"].astype(str).str.lower().str.strip()
    merged["answer"] = merged["answer"].astype(str).str.strip()

    merged = merged.dropna(subset=["question", "answer"])

    return merged


# =====================================================
# BUILD MODEL + FAISS INDEX
# =====================================================

@st.cache_resource
def build_index(data):

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        data["question"].tolist(),
        show_progress_bar=True
    )

    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return model, index


# =====================================================
# ANSWER ENGINE
# =====================================================

def get_answer(query, filtered, model):

    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    embeddings = model.encode(filtered["question"].tolist())
    embeddings = np.array(embeddings).astype("float32")

    temp_index = faiss.IndexFlatL2(embeddings.shape[1])
    temp_index.add(embeddings)

    D, I = temp_index.search(query_vector, 1)

    result = filtered.iloc[I[0][0]]

    return result["answer"], result["language"]


# =====================================================
# STREAMLIT UI
# =====================================================

st.set_page_config(page_title="🌾 Agro Advisory AI", layout="wide")

st.title("🌾 AI Agriculture Advisory System")

st.write("Supports **English, Hindi, Telugu**")

# Load dataset
data = load_data()

# Build model
model, index = build_index(data)

# =====================================================
# USER INPUTS
# =====================================================

crop = st.selectbox(
    "Select Crop",
    sorted(data["crop"].unique())
)

region = st.selectbox(
    "Select Region",
    sorted(data["region"].unique())
)

soil = st.selectbox(
    "Select Soil Type",
    sorted(data["soil_type"].unique())
)

season = st.selectbox(
    "Select Season",
    sorted(data["season"].unique())
)

category = st.selectbox(
    "Select Category",
    sorted(data["category"].unique())
)

query = st.text_input("Describe your farming problem *")

# =====================================================
# FILTER DATA
# =====================================================

filtered = data[
    (data["crop"] == crop) &
    (data["region"] == region) &
    (data["soil_type"] == soil) &
    (data["season"] == season) &
    (data["category"] == category)
]

# =====================================================
# GENERATE ANSWER
# =====================================================

if st.button("Get Advisory"):

    # Mandatory question
    if query.strip() == "":
        st.error("⚠ Please enter your farming question.")
        st.stop()

    # If no dataset match
    if filtered.empty:

        st.warning("No exact match found. Showing closest advisory.")

        filtered = data[data["crop"] == crop]

    answer, language = get_answer(query, filtered, model)

    st.success(answer)

    st.info(f"Language: {language}")