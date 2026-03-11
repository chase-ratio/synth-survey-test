import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / "local.env")

OPENROUTER_API_KEY = os.environ["OPEN_ROUTER_API_KEY"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = {
    "gemini-2.5-flash": "google/gemini-2.5-flash",
    "gpt-5.4": "openai/gpt-5.4",
    "claude-sonnet-4.6": "anthropic/claude-sonnet-4.6",
    "grok-4": "x-ai/grok-4",
}

TEMPERATURE = 0.1  # Lowered from 0.2 for B3 run to reduce variance
MAX_TOKENS = 2048  # Gemini 2.5 Pro uses reasoning tokens from this budget
TIMEOUT_SECONDS = 60
CONCURRENCY_PER_MODEL = 10
REPLICATIONS = 5

DB_PATH = BASE_DIR / "results.db"
