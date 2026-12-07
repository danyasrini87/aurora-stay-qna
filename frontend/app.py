
import os
import streamlit as st
import requests

# Read the deployed backend URL from an environment variable; default supports local Docker.
BACKEND_URL = os.getenv("AURORASTAY_BACKEND_URL", "http://localhost:7860").rstrip("/")

st.set_page_config(page_title="Aurora Stay", page_icon="🏨", layout="wide")

with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, 3)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    top_p = st.slider("Top-p", 0.0, 1.0, 1.0, 0.05)
    max_tokens = st.slider("Max tokens", 64, 2048, 512, 64)

st.title("🏨 AuroraStay Hotel Policy Assistant")
st.write("Ask an AuroraStay policy question. Answers should be verified against the displayed sources before guest-facing use.")

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)

query = st.text_input("Your question", placeholder="e.g., What is the cancellation deadline for a flexible rate?")

if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        endpoint = "/v1/answer" if response_type == "Answer only" else "/v1/answer_with_relevant_chunks"
        payload = {
            "query": query,
            "k": k,
            "model_name": "gpt-4o-mini",
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Checking hotel policy documents…"):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=180)

            if response.status_code == 200:
                result = response.json()
                st.subheader("Answer")
                st.write(result["answer"])

                if response_type == "Answer + Relevant Chunks":
                    st.subheader("Relevant Chunks")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Source chunk {i}"):
                            st.write(chunk)
            else:
                st.error(f"The RAG API returned HTTP {response.status_code}: {response.text}")
        except requests.exceptions.RequestException as exc:
            st.error(f"Unable to connect to the RAG API. Verify that the backend is running and AURORASTAY_BACKEND_URL is public. Details: {exc}")
