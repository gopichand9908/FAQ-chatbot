# RAG FAQ Chatbot

Python FAQ chatbot using FastAPI, Streamlit, Ollama, ChromaDB, and sentence-transformers.

## Setup

```bash
cd faq-chatbot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install and start Ollama, then pull the model:

```bash
ollama pull qwen2.5:3b
ollama serve
```

If Ollama is not running, the backend still returns the best retrieved FAQ answer by default.
Set `ALLOW_EXTRACTIVE_FALLBACK=false` to require Ollama generation.

## Ingest FAQs

The included sample FAQ dataset is at `data/faq.csv` and contains `question` and `answer` columns.

```bash
python backend/ingest.py
```

To ingest another FAQ CSV:

```bash
python backend/ingest.py --csv path\to\faq.csv
```

## Run Backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Test the API:

```bash
curl -X POST http://localhost:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What is refund policy?\"}"
```

Expected response shape:

```json
{
  "answer": "Refunds are available within 7 days if the vehicle fails the agreed inspection conditions."
}
```

## Run Frontend

In a second terminal:

```bash
streamlit run frontend/app.py
```

Open the Streamlit URL shown in the terminal, usually `http://localhost:8501`.

## Optional MySQL Chat History

Set these environment variables before starting FastAPI:

```bash
set MYSQL_HOST=localhost
set MYSQL_USER=root
set MYSQL_PASSWORD=your_password
set MYSQL_DATABASE=faq_chatbot
```

When all variables are set, chat history is stored in a `chat_history` table. If MySQL is not configured or unavailable, chat still works without persistence.

## Notes

- The chatbot retrieves the top 3 similar FAQs from ChromaDB.
- The prompt instructs Ollama to answer only from retrieved context.
- If no relevant answer is available, the model is instructed to say: `I don't know based on available data.`
