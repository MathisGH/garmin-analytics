import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from eval.retrieval import show_top

load_dotenv()
client = genai.Client()
questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))

by_id = {q["id"]: q for q in questions}
show_top(client, by_id["q08"])
show_top(client, by_id["q04"])