# FinBase AI – Financial Customer Support Assistant

## Overview
FinBase AI is an AI-powered financial customer support assistant built using Retrieval-Augmented Generation (RAG). It answers customer questions using FinBase policy documents and provides source references to support its responses.

## Features
- Answers questions using six financial policy PDF documents.
- Retrieves relevant information using FAISS vector search.
- Generates grounded responses using Google Gemini.
- Provides source document and page references.
- Handles unsupported questions by indicating when information is unavailable.
- Interactive chat interface built with Streamlit.

## Technology Stack
- **Python** – Application development
- **Streamlit** – User interface
- **Google Gemini API** – Embeddings and answer generation
- **FAISS** – Vector similarity search
- **PyMuPDF** – PDF text extraction
- **NumPy** – Embedding processing

## Project Structure

```text
FinBase_AI_Assistant/
│
├── app.py
├── ingest.py
├── rag_pipeline.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── data/
│   ├── sample_1.pdf
│   ├── sample_2.pdf
│   ├── sample_3.pdf
│   ├── sample_4.pdf
│   ├── sample_5.pdf
│   └── sample_6.pdf
│
└── vectorstore/
    ├── finbase.index
    └── metadata.json
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Akritisohane123/FinBase-AI-Customer-Support.git
cd FinBase-AI-Customer-Support
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your API key to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

## RAG Architecture

1. **Document Ingestion:** PDF policy documents are extracted using PyMuPDF.
2. **Text Chunking:** Extracted text is divided into smaller overlapping chunks.
3. **Embedding Generation:** Google Gemini generates vector embeddings.
4. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
5. **Retrieval:** Relevant policy chunks are retrieved based on the user's question.
6. **Answer Generation:** Gemini generates an answer grounded in the retrieved policy context.
7. **Source References:** The assistant provides document and page references.

## Design Choices

- FAISS was selected for efficient similarity-based retrieval.
- Gemini was used for embedding generation and response generation.
- PDF page metadata is retained to support source references.
- A fallback response is used when the retrieved policy context does not contain the requested information.

## Evaluation

The application was tested using questions covering:

- Personal loan eligibility
- UPI payments and refunds
- Fixed deposit policies
- Video KYC requirements
- Unsupported financial information

The tests checked answer accuracy, retrieval relevance, source references, and handling of unavailable information.

## Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:** https://finbase-ai-customer-support-ovdtyckbs438khegy5kwyy.streamlit.app/

## GitHub Repository

https://github.com/Akritisohane123/FinBase-AI-Customer-Support

## Security

API keys and environment variables are excluded from version control using `.gitignore`.

## Author

FinBase AI – NxtWave Hiring Assessment