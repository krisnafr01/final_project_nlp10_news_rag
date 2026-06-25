"""Central config buat seluruh project. Import dari sini biar konsisten."""
from pathlib import Path

# === Paths ===
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = ROOT_DIR / "models"
CHROMA_DIR = ROOT_DIR / "chroma_db"
REPORTS_DIR = ROOT_DIR / "reports"

# === Files ===
ARTICLES_RAW = RAW_DIR / "articles.csv"
ARTICLES_CLEAN = PROCESSED_DIR / "articles_clean.csv"
ARTICLES_SENTIMENT = PROCESSED_DIR / "articles_with_sentiment.csv"
CHUNKS_FILE = PROCESSED_DIR / "chunks.csv"

# === Scraping ===
CATEGORIES = {
    "news":    "https://news.detik.com/indeks",
    "finance": "https://finance.detik.com/indeks",
    "sport":   "https://sport.detik.com/indeks",
    "inet":    "https://inet.detik.com/indeks",      # teknologi
    "health":  "https://health.detik.com/indeks",
}
ARTICLES_PER_CATEGORY = 250
TOTAL_TARGET = ARTICLES_PER_CATEGORY * len(CATEGORIES)

# === Models ===
SENTIMENT_MODEL = "mdhugol/indonesia-bert-sentiment-classification"
CLASSIFIER_BASE = "indobenchmark/indobert-base-p1"
CLASSIFIER_FINETUNED = MODELS_DIR / "indobert_classifier"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# === Sentiment label mapping ===
SENTIMENT_LABEL_MAP = {
    "LABEL_0": "positif",
    "LABEL_1": "netral",
    "LABEL_2": "negatif",
}

# === Classification labels (order penting buat training) ===
CATEGORY_LABELS = list(CATEGORIES.keys())
LABEL2ID = {label: i for i, label in enumerate(CATEGORY_LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# === RAG ===
CHUNK_SIZE = 500          # token per chunk
CHUNK_OVERLAP = 50
TOP_K_RETRIEVAL = 5

# === LLM ===
GROQ_MODEL = "llama-3.1-8b-instant"   # cek model availability di Groq dashboard
GEMINI_MODEL = "gemini-1.5-flash"
