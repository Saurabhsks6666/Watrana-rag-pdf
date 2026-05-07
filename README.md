# 🔧 Watrana PDF RAG — Service Manual Assistant

Search BT REFLEX forklift manual by error code, warning code, or parameter.

## Setup (5 minutes)

### Step 1 — Install libraries
```bash
cd watrana-pdf-rag
pip install -r requirements.txt
```

### Step 2 — Make sure Ollama is running
```bash
# Terminal 1: Start Ollama
ollama serve

# Pull models (one time only)
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### Step 3 — Start the app
```bash
# Terminal 2: Start the RAG server
python app.py
```

### Step 4 — Open browser
```
http://localhost:5000
```

### Step 5 — Build index (first time only)
- Click **"↻ REBUILD INDEX"** in the top right
- Wait 2-5 minutes for PDF indexing
- You'll see vector count update in the sidebar

---

## Usage

- Type: `"What is error code 28?"` → Gets exact description + causes + steps
- Type: `"Code 13"` → Gets height sensor error details
- Type: `"What does parameter 28 do?"` → Gets parameter description
- Use Quick Search buttons in the sidebar

## Adding More PDFs

1. Put PDF files in: `data/pdfs/`
2. Click **"↻ REBUILD INDEX"**
3. All PDFs will be searchable

## Project Structure
```
watrana-pdf-rag/
├── app.py              ← Flask server
├── rag_engine.py       ← Core RAG logic
├── requirements.txt
├── data/
│   └── pdfs/           ← Put your PDFs here
│       └── Boek_engels.pdf
└── templates/
    └── index.html      ← UI
```
