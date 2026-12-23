
import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")

FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.66"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.70"))

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))

DATA_DIR = os.getenv("DATA_DIR", "data")
