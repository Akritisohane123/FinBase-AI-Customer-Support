
import os
import json
import time
import numpy as np
import pymupdf
import faiss

from google import genai
from dotenv import load_dotenv

# Load Gemini API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Please check your .env file."
    )

client = genai.Client(api_key=api_key)

# Folder and file paths
DATA_FOLDER = "data"
VECTOR_FOLDER = "vectorstore"

INDEX_PATH = os.path.join(VECTOR_FOLDER, "finbase.index")
METADATA_PATH = os.path.join(VECTOR_FOLDER, "metadata.json")
CACHE_PATH = os.path.join(VECTOR_FOLDER, "embeddings_cache.npy")

BATCH_SIZE = 10
EMBEDDING_DIMENSION = 768


# STEP 1: Extract text from PDFs
def extract_pdf_pages():

    documents = []

    if not os.path.isdir(DATA_FOLDER):
        raise FileNotFoundError("Data folder not found.")

    pdf_files = sorted([
        file for file in os.listdir(DATA_FOLDER)
        if file.lower().endswith(".pdf")
    ])

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found inside the data folder."
        )

    for filename in pdf_files:

        print(f"Reading: {filename}")

        path = os.path.join(DATA_FOLDER, filename)

        with pymupdf.open(path) as pdf:

            for page_number, page in enumerate(pdf):

                text = page.get_text("text").strip()

                if text:
                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_number + 1
                    })

    return documents


# STEP 2: Split documents into chunks
def split_into_chunks(documents, chunk_size=1000, overlap=150):

    chunks = []

    for document in documents:

        text = document["text"]
        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"]
                })

            start += chunk_size - overlap

    return chunks


# STEP 3: Generate embeddings with rate-limit handling
def create_embeddings(texts):

    all_embeddings = []

    # Resume previously completed batches when possible
    if os.path.exists(CACHE_PATH):
        cached = np.load(CACHE_PATH)

        if (
            cached.ndim == 2
            and cached.shape[1] == EMBEDDING_DIMENSION
            and len(cached) <= len(texts)
        ):
            all_embeddings = cached.tolist()
            print(f"Resuming from {len(all_embeddings)} embeddings.")
        else:
            print("Old embedding cache is invalid. Starting again.")

    start_index = len(all_embeddings)

    for i in range(start_index, len(texts), BATCH_SIZE):

        batch = texts[i:i + BATCH_SIZE]

        print(
            f"Generating embeddings: "
            f"{i + 1} to {min(i + BATCH_SIZE, len(texts))} "
            f"of {len(texts)}"
        )

        while True:

            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config={
                        "output_dimensionality": EMBEDDING_DIMENSION
                    }
                )

                batch_embeddings = [
                    item.values for item in response.embeddings
                ]

                all_embeddings.extend(batch_embeddings)

                # Save progress after every successful batch
                np.save(
                    CACHE_PATH,
                    np.array(all_embeddings, dtype="float32")
                )

                break

            except Exception as error:

                error_message = str(error)

                if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:

                    print(
                        "Gemini rate limit reached. "
                        "Waiting 65 seconds before retrying..."
                    )

                    time.sleep(65)

                else:
                    raise error

        # Keep request rate below the free-tier limit
        if i + BATCH_SIZE < len(texts):
            time.sleep(7)

    return np.array(all_embeddings, dtype="float32")


# STEP 4: Build and save the FAISS index
def main():

    os.makedirs(VECTOR_FOLDER, exist_ok=True)

    print("\n========== FINBASE RAG INGESTION ==========\n")

    print("Reading PDF documents...")

    documents = extract_pdf_pages()

    if not documents:
        print("No readable PDF text found.")
        return

    print(f"Extracted {len(documents)} PDF pages.")

    print("\nSplitting documents into chunks...")

    chunks = split_into_chunks(documents)

    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        print("No text chunks available.")
        return

    # Save metadata
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nGenerating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    print("\nCreating FAISS index...")

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    # Save index
    faiss.write_index(index, INDEX_PATH)

    print("\n========== SUCCESS ==========")
    print(f"PDF pages processed: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Embeddings generated: {len(embeddings)}")
    print(f"FAISS index: {INDEX_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print("=============================")


if __name__ == "__main__":
    main()
