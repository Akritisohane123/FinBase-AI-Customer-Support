
import os
import json
import numpy as np
import faiss

from dotenv import load_dotenv
from google import genai

load_dotenv()

# -----------------------------
# CONFIGURATION
# -----------------------------

VECTOR_FOLDER = "vectorstore"
INDEX_PATH = os.path.join(VECTOR_FOLDER, "finbase.index")
METADATA_PATH = os.path.join(VECTOR_FOLDER, "metadata.json")

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

TOP_K = 10

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# -----------------------------
# LOAD KNOWLEDGE BASE
# -----------------------------

def load_knowledge_base():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            "FAISS index not found. Please run ingest.py first."
        )

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            "Metadata file not found. Please run ingest.py first."
        )

    index = faiss.read_index(INDEX_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return index, metadata


# -----------------------------
# EMBED USER QUESTION
# -----------------------------

def embed_question(question):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config={
            "output_dimensionality": 768
        }
    )

    embedding = np.array(
        response.embeddings[0].values,
        dtype="float32"
    ).reshape(1, -1)

    faiss.normalize_L2(embedding)

    return embedding


# -----------------------------
# RETRIEVE RELEVANT DOCUMENTS
# -----------------------------

def retrieve_documents(question, index, metadata):

    question_embedding = embed_question(question)

    scores, indices = index.search(
        question_embedding,
        TOP_K
    )

    results = []

    question_words = set(
        question.lower()
        .replace("?", "")
        .replace(",", "")
        .split()
    )

    # Ignore common words that do not help identify a topic
    stop_words = {
        "what", "is", "the", "a", "an", "how",
        "do", "does", "can", "i", "my", "for",
        "to", "of", "and", "in", "on", "are",
        "please", "explain", "tell", "me", "about"
    }

    question_keywords = {
        word for word in question_words
        if len(word) > 2 and word not in stop_words
    }

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        document = metadata[idx].copy()

        document_text = document.get(
            "text", ""
        ).lower()

        keyword_matches = sum(
            1 for word in question_keywords
            if word in document_text
        )

        # Combine semantic similarity and keyword relevance
        final_score = (
            float(score) + keyword_matches * 0.015
        )

        if final_score < 0.35:
            continue

        document["score"] = final_score

        results.append(document)

    # Highest relevance first
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Remove repeated or nearly identical chunks
    unique_results = []
    seen_texts = set()

    for document in results:

        text = document.get("text", "").strip()
        normalized_text = " ".join(text.lower().split())

        if not normalized_text:
            continue

        if normalized_text in seen_texts:
            continue

        seen_texts.add(normalized_text)
        unique_results.append(document)

    return unique_results


# -----------------------------
# GENERATE GROUNDED ANSWER
# -----------------------------

def generate_answer(question, documents):

    if not documents:
        return (
            "I couldn't find sufficient information "
            "about this in the FinBase policy documents. "
            "Please contact FinBase customer support."
        )

    context_parts = []

    for number, document in enumerate(documents, start=1):

        source = document.get("source", "Unknown source")
        page = document.get("page", "Unknown page")
        content = document.get("text", "")

        context_parts.append(
            f"[Source {number}: {source}, Page {page}]\n"
            f"{content}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are FinBase AI, a financial customer support assistant.

Answer the customer's question using ONLY the policy
information provided in the context below.

IMPORTANT RULES:

1. Do not invent policies, fees, limits, timelines, or requirements.
2. If the answer is not available in the context,
   clearly say that the information is not available.
3. Explain the answer in simple, professional language.
4. Use bullet points when explaining processes.
5. Include relevant conditions, limits, and exceptions.
6. Cite the source document and page number for each
   important policy statement.
7. Do not cite a source unless it supports the statement.
8. If different sources appear inconsistent, mention
   the inconsistency rather than guessing.

CUSTOMER QUESTION:
{question}

POLICY CONTEXT:
{context}

Write a clear and helpful answer with relevant citations.
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text


# -----------------------------
# MAIN CHATBOT FUNCTION
# -----------------------------

def ask_finbase(question):

    if not question or not question.strip():
        return "Please enter a question."

    index, metadata = load_knowledge_base()

    documents = retrieve_documents(
        question,
        index,
        metadata
    )

    answer = generate_answer(
        question,
        documents
    )

    return answer
