import pandas as pd
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

# =====================================================
# 1️⃣ LOAD & PREPARE DATA (ROBUST VERSION)
# =============================================git --version========

@st.cache_data
def load_and_prepare_data():

    # -------- LOAD FILES --------
 data = pd.read_excel("C:/Users/MOHIT/Desktop/python/agro_chatbot_dataset_tomato_potato_cucumber_30000.xlsx")

    # -------- STANDARDIZE KCC --------
    kcc.columns = kcc.columns.str.lower()

    question_col = next((c for c in kcc.columns if "query" in c or "question" in c), None)
    answer_col = next((c for c in kcc.columns if "answer" in c or "response" in c), None)
    crop_col = next((c for c in kcc.columns if "crop" in c), None)
    region_col = next((c for c in kcc.columns if "state" in c or "region" in c or "district" in c), None)

    kcc_clean = pd.DataFrame()
    kcc_clean["question"] = kcc[question_col] if question_col else None
    kcc_clean["answer"] = kcc[answer_col] if answer_col else None
    kcc_clean["crop"] = kcc[crop_col] if crop_col else None
    kcc_clean["region"] = kcc[region_col] if region_col else None
    kcc_clean["source"] = "KCC"

    # -------- STANDARDIZE AGROQA --------
    agroqa.columns = agroqa.columns.str.lower()

    agro_question = next((c for c in agroqa.columns if "question" in c), None)
    agro_answer = next((c for c in agroqa.columns if "answer" in c), None)

    agro_clean = pd.DataFrame()
    agro_clean["question"] = agroqa[agro_question]
    agro_clean["answer"] = agroqa[agro_answer]
    agro_clean["crop"] = None
    agro_clean["region"] = None
    agro_clean["source"] = "AgroQA"

    # -------- MERGE --------
    merged = pd.concat([kcc_clean, agro_clean], ignore_index=True)

    merged["question"] = merged["question"].astype(str).str.lower().str.strip()
    merged["answer"] = merged["answer"].astype(str).str.strip()

    merged = merged.dropna(subset=["question", "answer"])
    merged = merged.drop_duplicates(subset=["question"])

    return merged


# =====================================================
# 2️⃣ BUILD EMBEDDING MODEL + FAISS INDEX
# =====================================================

@st.cache_resource
def build_model_and_index(data):

    model = SentenceTransformer("all-MiniLM-L6-v2")

    questions = data["question"].tolist()
    embeddings = model.encode(questions, show_progress_bar=True)

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return model, index


# =====================================================
# 3️⃣ CONTEXT DETECTION
# =====================================================

def detect_crop(query, dataset):
    crops = dataset["crop"].dropna().unique()
    for crop in crops:
        if str(crop).lower() in query.lower():
            return crop
    return None


def detect_region(query, dataset):
    regions = dataset["region"].dropna().unique()
    for region in regions:
        if str(region).lower() in query.lower():
            return region
    return None


# =====================================================
# 4️⃣ ANSWER RETRIEVAL
# =====================================================

def get_answer(query, data, model, index):

    query = query.lower()

    crop = detect_crop(query, data)
    region = detect_region(query, data)

    filtered_data = data.copy()

    if crop:
        filtered_data = filtered_data[filtered_data["crop"] == crop]

    if region:
        filtered_data = filtered_data[filtered_data["region"] == region]

    if filtered_data.empty:
        filtered_data = data

    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    D, I = index.search(query_vector, k=3)

    best_index = I[0][0]

    return data.iloc[best_index]["answer"], crop, region


# =====================================================
# 5️⃣ STREAMLIT UI
# =====================================================

st.set_page_config(page_title="🌾 Industry Agro Chatbot", layout="wide")

st.title("🌾 Industry-Level Agro Advisory Chatbot")
st.write("Using KCC + AgroQA | Semantic Search + Context Filtering")

with st.spinner("Loading datasets..."):
    data = load_and_prepare_data()

with st.spinner("Building semantic index (first time may take time)..."):
    model, index = build_model_and_index(data)

user_input = st.text_input("Ask your farming question:")

if st.button("Get Advisory"):
    if user_input:
        answer, detected_crop, detected_region = get_answer(
            user_input, data, model, index
        )

        if detected_crop:
            st.info(f"Detected Crop: {detected_crop}")

        if detected_region:
            st.info(f"Detected Region: {detected_region}")

        st.success(answer)
    else:
        st.warning("Please enter a question.")