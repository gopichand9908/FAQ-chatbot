import argparse
import os
from typing import List

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FAQ_PATH = os.path.join(BASE_DIR, "data", "faq.csv")
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(BASE_DIR, "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "faq_collection")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def load_faq_csv(csv_path: str) -> pd.DataFrame:
    """Load and validate a FAQ CSV with question and answer columns."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"FAQ CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = {"question", "answer"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "FAQ CSV must contain columns: question, answer. "
            f"Missing: {', '.join(sorted(missing_columns))}"
        )

    df = df.dropna(subset=["question", "answer"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df = df[(df["question"] != "") & (df["answer"] != "")]

    if df.empty:
        raise ValueError("FAQ CSV has no valid question/answer rows.")

    return df.reset_index(drop=True)


def build_documents(df: pd.DataFrame) -> List[str]:
    """Convert FAQ rows into documents optimized for semantic retrieval."""
    return [
        f"Question: {row.question}\nAnswer: {row.answer}"
        for row in df.itertuples(index=False)
    ]


def get_embedding_function():
    """Create the MiniLM embedding function used by ChromaDB."""
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    except Exception:
        # Keeps ingestion usable on machines where PyTorch DLLs fail to load.
        return embedding_functions.DefaultEmbeddingFunction()


def ingest_faq(csv_path: str = DEFAULT_FAQ_PATH, reset: bool = True) -> int:
    """Embed FAQ rows and store them in a persistent ChromaDB collection."""
    df = load_faq_csv(csv_path)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"faq-{index}" for index in range(len(df))]
    documents = build_documents(df)
    metadatas = [
        {
            "faq_id": str(index + 1),
            "question": row.question,
            "answer": row.answer,
        }
        for index, row in enumerate(df.itertuples(index=False))
    ]

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(df)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the ingestion script."""
    parser = argparse.ArgumentParser(description="Ingest FAQ CSV into ChromaDB.")
    parser.add_argument(
        "--csv",
        default=DEFAULT_FAQ_PATH,
        help="Path to FAQ CSV. Defaults to data/faq.csv.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/upsert into the existing collection instead of resetting it.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    total = ingest_faq(csv_path=args.csv, reset=not args.append)
    print(f"Ingested {total} FAQ entries into ChromaDB at {CHROMA_DIR}.")
