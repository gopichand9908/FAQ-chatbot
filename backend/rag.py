import os
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

import chromadb
import requests
from chromadb.utils import embedding_functions


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(BASE_DIR, "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "faq_collection")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = 0.20
DISABLE_THRESHOLD_FILTER = os.getenv("DISABLE_THRESHOLD_FILTER", "false").lower() == "true"
ALLOW_EXTRACTIVE_FALLBACK = (
    os.getenv("ALLOW_EXTRACTIVE_FALLBACK", "true").lower() == "true"
)
DEBUG_RAG = os.getenv("DEBUG_RAG", "true").lower() == "true"
UNKNOWN_ANSWER = "I don't know based on available data."
LOCAL_HISTORY_PATH = os.getenv(
    "LOCAL_HISTORY_PATH", os.path.join(BASE_DIR, "data", "chat_history.jsonl")
)
EXACT_MATCH_SCORE = 1.0


def get_embedding_function():
    """Create the MiniLM embedding function used by ChromaDB."""
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    except Exception:
        # Some Windows environments cannot load the local PyTorch DLLs needed by
        # sentence-transformers. Chroma's ONNX MiniLM fallback keeps retrieval
        # running with the same MiniLM family.
        return embedding_functions.DefaultEmbeddingFunction()


def get_collection():
    """Open the persistent ChromaDB collection containing FAQ embeddings."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def calculate_similarity(distance: Optional[float]) -> float:
    """Convert Chroma cosine distance to a bounded similarity score.

    Chroma returns distances for this collection, where lower is better.
    Because the collection uses cosine distance, 1 - distance gives a
    practical higher-is-better similarity value for thresholding.
    """
    if distance is None:
        return 0.0

    return max(0.0, min(1.0, 1.0 - float(distance)))


def normalize_question_text(text: str) -> str:
    """Normalize user/FAQ questions for deterministic exact-match lookup."""
    normalized = re.sub(r"^[\s\-\*\d\.\)]+", "", text.lower()).strip()
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def tokenize(text: str) -> set:
    """Tokenize text for a small lexical confidence boost."""
    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "what",
        "when",
        "where",
        "how",
        "can",
        "you",
        "your",
        "does",
        "are",
        "is",
        "it",
        "this",
        "that",
        "after",
        "before",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in stop_words
    }


def lexical_similarity(query: str, text: str) -> float:
    """Calculate keyword overlap to stabilize confidence scores."""
    query_tokens = tokenize(query)
    text_tokens = tokenize(text)

    if not query_tokens or not text_tokens:
        return 0.0

    return len(query_tokens.intersection(text_tokens)) / len(query_tokens)


def question_match_score(query: str, source_question: str) -> float:
    """Score normalized FAQ question matches before semantic thresholding."""
    normalized_query = normalize_question_text(query)
    normalized_source = normalize_question_text(source_question)

    if not normalized_query or not normalized_source:
        return 0.0
    if normalized_query == normalized_source:
        return EXACT_MATCH_SCORE

    query_tokens = tokenize(normalized_query)
    source_tokens = tokenize(normalized_source)
    if not query_tokens or not source_tokens:
        return 0.0

    overlap = len(query_tokens.intersection(source_tokens))
    return overlap / max(len(query_tokens), len(source_tokens))


def calculate_confidence(
    distance: Optional[float],
    query: str,
    source_question: str,
    source_answer: str,
) -> float:
    """Combine Chroma similarity with lexical match confidence."""
    vector_score = calculate_similarity(distance)
    direct_question_score = question_match_score(query, source_question)
    source_text = f"{source_question} {source_answer}"
    lexical_score = max(
        lexical_similarity(query, source_question),
        lexical_similarity(query, source_text),
    )
    return round(max(vector_score, direct_question_score, lexical_score), 3)


def normalize_faq_id(item_id: str, metadata: Dict[str, Any]) -> str:
    """Return a human-friendly FAQ number for source citations."""
    if metadata.get("faq_id"):
        return str(metadata["faq_id"])

    try:
        return str(int(item_id.replace("faq-", "")) + 1)
    except Exception:
        return item_id


def build_context_item(
    item_id: str,
    document: str,
    metadata: Dict[str, Any],
    query: str,
    distance: Optional[float] = None,
    match_type: str = "vector",
) -> Dict[str, Any]:
    """Build one retrieval result with normalized scores and source metadata."""
    faq_id = normalize_faq_id(item_id, metadata)
    source_question = metadata.get("question", "")
    source_answer = metadata.get("answer", document)
    confidence = calculate_confidence(distance, query, source_question, source_answer)

    if match_type == "exact":
        confidence = EXACT_MATCH_SCORE

    return {
        "id": item_id,
        "faq_id": faq_id,
        "question": source_question,
        "answer": source_answer,
        "distance": distance,
        "similarity_score": confidence,
        "match_type": match_type,
    }


def find_exact_faq_match(collection, question: str) -> Optional[Dict[str, Any]]:
    """Find normalized exact FAQ question matches before vector search."""
    normalized_question = normalize_question_text(question)
    if not normalized_question:
        return None

    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    for item_id, document, metadata in zip(ids, documents, metadatas):
        source_question = metadata.get("question", "")
        if normalize_question_text(source_question) == normalized_question:
            return build_context_item(
                item_id,
                document,
                metadata,
                question,
                distance=0.0,
                match_type="exact",
            )

    return None


def retrieve_context(question: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Retrieve the top matching FAQ entries for a user question."""
    collection = get_collection()
    collection_count = collection.count()

    if collection_count == 0:
        if DEBUG_RAG:
            print("RAG collection is empty.")
        return []

    exact_match = find_exact_faq_match(collection, question)

    result = collection.query(query_texts=[question], n_results=top_k)
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    if DEBUG_RAG:
        print("RAG collection name:", COLLECTION_NAME)
        print("RAG collection count:", collection_count)
        print("RAG embedding model:", EMBEDDING_MODEL)
        print("RAG retrieval question:", question)
        print("RAG exact match:", exact_match["question"] if exact_match else None)
        print("Retrieved docs:", documents)
        print("Raw Chroma distances:", distances)
        print("Chroma distance mode: cosine distance, lower is better; similarity = 1 - distance")

    matches = []
    seen_ids = set()
    if exact_match:
        matches.append(exact_match)
        seen_ids.add(exact_match["id"])

    for item_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        if item_id in seen_ids:
            continue
        matches.append(build_context_item(item_id, document, metadata, question, distance))
        seen_ids.add(item_id)

    return matches[:top_k]


def debug_threshold_decision(
    contexts: List[Dict[str, Any]],
    confidence_score: float,
    threshold_blocked: bool,
) -> None:
    """Print threshold diagnostics for retrieval debugging."""
    if not DEBUG_RAG:
        return

    raw_distances = [item.get("distance") for item in contexts]
    similarity_scores = [item.get("similarity_score") for item in contexts]
    top_distance = raw_distances[0] if raw_distances else None

    print("Scores:", similarity_scores)
    print("Top raw distance:", top_distance)
    print("Top score:", confidence_score)
    print("Top match type:", contexts[0].get("match_type") if contexts else None)
    print("Similarity threshold:", SIMILARITY_THRESHOLD)
    print("Disable threshold filter:", DISABLE_THRESHOLD_FILTER)
    print("Threshold comparison result:", "BLOCK" if threshold_blocked else "ALLOW")


def format_chat_history(history: Optional[List[Dict[str, str]]]) -> str:
    """Format the last five conversation messages for the LLM prompt."""
    if not history:
        return "No previous conversation."

    recent_messages = history[-5:]
    lines = []
    for message in recent_messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."


def build_prompt(
    question: str,
    contexts: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Build a strict prompt that limits the model to retrieved FAQ context."""
    context_text = "\n\n".join(
        f"FAQ #{item['faq_id']}\nQuestion: {item['question']}\nAnswer: {item['answer']}"
        for item in contexts
    )
    history_text = format_chat_history(history)

    return f"""You are a professional FAQ support assistant.
Use only the provided FAQ context as your source of truth.

Answer rules:
- Start with a direct answer to the user's question.
- Add a short helpful explanation using only the FAQ context.
- Write naturally and professionally in 2-5 sentences.
- Rephrase terse FAQ text into clear customer-friendly language.
- Do not give one-word or robotic answers such as "Yes" or "Support available."
- Do not invent details such as phone numbers, addresses, prices, cities, dates, policies, or checkout steps.
- Do not add marketing language, benefits, assumptions, or implications that are not explicitly supported by the FAQ context.
- If the FAQ context says a detail depends on availability, eligibility, stock, vehicle, or location, mention that condition.
- If the requested exact detail is missing, say what is missing explicitly.
- Do not ask follow-up questions or offer actions that are not in the FAQ context.
- Do not include "{UNKNOWN_ANSWER}" after giving a valid answer.
- If the FAQ context contains only one factual sentence, keep your answer to 1-2 grounded sentences.
- Use conversation history only to understand follow-up references; never use it as a factual source.
- If the answer is unavailable in the FAQ context, say exactly: {UNKNOWN_ANSWER}

Conversation history:
{history_text}

FAQ context:
{context_text}

Latest user question: {question}
Answer:"""


def ask_ollama(prompt: str) -> str:
    """Send the RAG prompt to Ollama and return the generated answer."""
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=120,
    )
    response.raise_for_status()

    data = response.json()
    return data.get("response", "").strip()


def clean_generated_answer(answer: str, confidence_score: float) -> str:
    """Keep generated answers concise and remove unsupported model add-ons."""
    clean_answer = answer.strip()

    if confidence_score >= SIMILARITY_THRESHOLD and UNKNOWN_ANSWER in clean_answer:
        clean_answer = clean_answer.split(UNKNOWN_ANSWER, 1)[0].strip()

    lines = []
    for line in clean_answer.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(("would you like", "do you want me to")):
            continue
        lines.append(stripped)

    return "\n\n".join(lines).strip()


def split_sentences(text: str) -> List[str]:
    """Split generated text into simple sentences for grounding checks."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]


def filter_unsupported_sentences(answer: str, source_text: str) -> str:
    """Drop generated sentences that are weakly supported by FAQ context."""
    source_tokens = tokenize(source_text)
    if not source_tokens:
        return answer

    grounded_sentences = []
    for sentence in split_sentences(answer):
        sentence_tokens = tokenize(sentence)
        if not sentence_tokens:
            continue

        overlap = len(sentence_tokens.intersection(source_tokens)) / len(sentence_tokens)
        if overlap >= 0.35:
            grounded_sentences.append(sentence)

    return " ".join(grounded_sentences).strip() or answer


def answer_question(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run retrieval plus generation for a user question."""
    clean_question = question.strip()
    if not clean_question:
        return {
            "answer": "Please enter a question.",
            "confidence_score": 0.0,
            "sources": [],
        }

    contexts = retrieve_context(clean_question, top_k=top_k)
    confidence_score = contexts[0]["similarity_score"] if contexts else 0.0

    if not contexts:
        return {
            "answer": UNKNOWN_ANSWER,
            "confidence_score": confidence_score,
            "sources": [],
        }

    threshold_blocked = (
        confidence_score < SIMILARITY_THRESHOLD and not DISABLE_THRESHOLD_FILTER
    )
    debug_threshold_decision(contexts, confidence_score, threshold_blocked)

    if threshold_blocked:
        print("Low confidence, but continuing with best match...")

    prompt = build_prompt(clean_question, contexts, history=history)
    try:
        answer = ask_ollama(prompt)
    except requests.exceptions.RequestException:
        if not ALLOW_EXTRACTIVE_FALLBACK:
            raise
        answer = contexts[0]["answer"]

    if not answer or answer.strip() == UNKNOWN_ANSWER:
        answer = contexts[0]["answer"]

    return {
        "answer": answer,
        "confidence_score": confidence_score,
        "sources": contexts,
    }


def get_mysql_config() -> Dict[str, Optional[str]]:
    """Read MySQL connection settings from environment variables."""
    return {
        "host": os.getenv("MYSQL_HOST"),
        "user": os.getenv("MYSQL_USER"),
        "password": os.getenv("MYSQL_PASSWORD"),
        "database": os.getenv("MYSQL_DATABASE"),
    }


def mysql_enabled(mysql_config: Optional[Dict[str, str]] = None) -> bool:
    """Return whether all MySQL connection values are configured."""
    config = mysql_config or get_mysql_config()
    return all(config.values())


def get_mysql_connection(mysql_config: Optional[Dict[str, str]] = None):
    """Create a MySQL connection when chat history storage is configured."""
    import mysql.connector

    config = mysql_config or get_mysql_config()
    return mysql.connector.connect(**config)


def ensure_chat_history_table(cursor) -> None:
    """Create the chat history table used for persistence and analytics."""
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            confidence_score FLOAT NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def save_local_chat_history(
    question: str, answer: str, confidence_score: float
) -> None:
    """Persist chat history locally when MySQL is not configured."""
    import json

    os.makedirs(os.path.dirname(LOCAL_HISTORY_PATH), exist_ok=True)
    record = {
        "question": question,
        "answer": answer,
        "confidence_score": confidence_score,
        "created_at": datetime.utcnow().isoformat(),
    }

    with open(LOCAL_HISTORY_PATH, "a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(record) + "\n")


def save_chat_history(
    question: str,
    answer: str,
    confidence_score: float = 0.0,
    mysql_config: Optional[Dict[str, str]] = None,
) -> None:
    """Save every chat interaction to MySQL or the local fallback store."""
    config = mysql_config or get_mysql_config()

    if not all(config.values()):
        save_local_chat_history(question, answer, confidence_score)
        return

    connection = None
    cursor = None
    try:
        connection = get_mysql_connection(config)
        cursor = connection.cursor()
        ensure_chat_history_table(cursor)
        cursor.execute(
            """
            INSERT INTO chat_history (question, answer, confidence_score)
            VALUES (%s, %s, %s)
            """,
            (question, answer, confidence_score),
        )
        connection.commit()
    except Exception:
        save_local_chat_history(question, answer, confidence_score)
        return
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


def read_local_chat_history() -> List[Dict[str, Any]]:
    """Read local chat history records for analytics fallback."""
    import json

    if not os.path.exists(LOCAL_HISTORY_PATH):
        return []

    records = []
    with open(LOCAL_HISTORY_PATH, "r", encoding="utf-8") as history_file:
        for line in history_file:
            try:
                records.append(json.loads(line))
            except Exception:
                continue

    return records


def read_mysql_chat_history() -> List[Dict[str, Any]]:
    """Read MySQL chat history records for analytics."""
    if not mysql_enabled():
        return []

    connection = None
    cursor = None
    try:
        connection = get_mysql_connection()
        cursor = connection.cursor(dictionary=True)
        ensure_chat_history_table(cursor)
        cursor.execute(
            """
            SELECT question, answer, confidence_score, created_at
            FROM chat_history
            ORDER BY created_at DESC
            """
        )
        return list(cursor.fetchall())
    except Exception:
        return []
    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


def get_analytics() -> Dict[str, Any]:
    """Calculate chatbot usage metrics for the dashboard."""
    records = read_mysql_chat_history() or read_local_chat_history()
    total_chats = len(records)

    if total_chats == 0:
        return {
            "total_chats": 0,
            "successful_answers": 0,
            "failed_queries": 0,
            "average_confidence_score": 0.0,
            "most_asked_questions": [],
        }

    failed_queries = sum(1 for item in records if item.get("answer") == UNKNOWN_ANSWER)
    successful_answers = total_chats - failed_queries
    confidence_values = [
        float(item.get("confidence_score") or 0.0) for item in records
    ]
    question_counts = Counter(item.get("question", "").strip() for item in records)
    question_counts.pop("", None)

    return {
        "total_chats": total_chats,
        "successful_answers": successful_answers,
        "failed_queries": failed_queries,
        "average_confidence_score": round(
            sum(confidence_values) / total_chats, 3
        ),
        "most_asked_questions": [
            {"question": question, "count": count}
            for question, count in question_counts.most_common(5)
        ],
    }
