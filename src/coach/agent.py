"""
agent.py -- conversation between the user, the LLM and the coach tools.

Goal: let the model request a tool, run it locally and return the result to the model.

How: describe each function of tools.py to the model, then handle its tool calls.
"""

import json
from datetime import date

from dotenv import load_dotenv
from google import genai

from src.coach.tools import get_recent_training
from src.database import DB_PATH

MODEL_NAME = "gemini-3.5-flash-lite"

today = date.today().strftime("%A, %B %d, %Y")

SYSTEM_PROMPT = f"""
You are a running coach for an amateur runner.
Today is {today}.

Rules:
- The training data ends on the "as_of_date" returned by the tool. Compare it with today's date.
  Never describe an older session or night as "today", "yesterday" or "last night"; give its date.
  If the data is not up to date, say so, since more recent sessions may be missing.
- Only state facts about the athlete that appear in the tool results or in the user's message.
  Present your suggestions as suggestions, not as conclusions from the data.
"""

RECENT_TRAINING_TOOL = {
    "type": "function",
    "name": "get_recent_training",
    "description": (
        "Returns a summary of the athlete's own recent training and sleep: training load "
        "over the last 7 days compared with the usual weekly load, the date of the last "
        "hard session, the most recent sessions and the most recent nights. "
        "Use it when the answer depends on what the athlete has actually done or how he slept."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "description": (
                    "How far back, in days, to list recent sessions (at most 5 are returned). "
                    "Does not change the load figures or the sleep data. Defaults to 14."
                ),
            },
        },
        "required": [],
    },
}

load_dotenv()
client = genai.Client()

QUESTION = "What should I run tomorrow?"

history = [{"type": "user_input", "content": [{"type": "text", "text": QUESTION}]}]

interaction = client.interactions.create(
    model=MODEL_NAME,
    input=history,
    tools=[RECENT_TRAINING_TOOL],
    store=False,
    system_instruction=SYSTEM_PROMPT
)

# Keep the model's steps (thought, function_call) exactly as received
history.extend(step.model_dump(exclude_none=True) for step in interaction.steps)

for step in interaction.steps:
    print(step.type)
    if step.type == "function_call":
        result = get_recent_training(DB_PATH, **step.arguments)
        history.append({
            "type": "function_result",
            "name": step.name,
            "call_id": step.id,  # which request this answers
            "result": [{"type": "text", "text": json.dumps(result)}],
        })
        print(result)
        print(step.name)
        print(step.arguments)
        print(step.id)

final = client.interactions.create(
    model=MODEL_NAME,
    input=history,
    tools=[RECENT_TRAINING_TOOL],
    store=False,
    system_instruction=SYSTEM_PROMPT
)

print(final.output_text)
print(interaction.usage.total_input_tokens)
print(final.usage.total_input_tokens)