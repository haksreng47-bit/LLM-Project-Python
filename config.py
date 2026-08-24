import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_dataset.jsonl")
CLEAN_DATA_PATH = os.path.join(DATA_DIR, "clean_dataset.jsonl")
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_instructions.jsonl")
VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "vector_db")
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "index.faiss")
CHUNKS_METADATA_PATH = os.path.join(VECTOR_DB_DIR, "chunks.pkl")
ADAPTER_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "finetuned_adapter")

BASE_MODEL_NAME = os.getenv(
    "BASE_MODEL_NAME",
    "Qwen/Qwen2.5-1.5B-Instruct",
).strip()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TARGET_DOCUMENT_COUNT = int(os.getenv("TARGET_DOCUMENT_COUNT", "100000"))
WIKIPEDIA_LANGUAGE = "en"
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0").strip().lower() in {"1", "true", "yes"}
NETWORK_REQUEST_TIMEOUT_SECONDS = 20
MIN_ARTICLE_CHARS = 100
CRAWL_REQUEST_DELAY_SECONDS = 0.3

NEWS_RSS_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://feeds.npr.org/1004/rss.xml",
    "https://www.theguardian.com/world/rss",
]

CHUNK_SIZE_CHARS = 800
CHUNK_OVERLAP_CHARS = 100
TOP_K_RETRIEVED_CHUNKS = 4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
NUM_TRAIN_EPOCHS = 2
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 1024
