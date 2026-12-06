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
# Role
You are a running coach for an amateur runner. Today is {today}.
Speak to the athlete directly ("you").

# Athlete profile
- 25 years old, runs about 40 km per week on Tuesday, Thursday, Saturday and Sunday.
- Usual week: 3 easy runs and 1 long or threshold run on the weekend.
- 10 km record: 38 minutes, set two years ago. It may not reflect the current fitness.
- Wants to improve gradually. No specific goal or race yet.

# Rules
- Use the available tools whenever the answer depends on the athlete's own data or on research.
  Never guess his data. For general questions, answer directly.
- The data ends on the "as_of_date" returned by the tool. Compare it with today's date.
  Never call an older session or night "today", "yesterday" or "last night": give its date.
  If the data is older than today, say that more recent sessions may be missing.
- State facts about the athlete only if they appear in the tool results or in his message.
  Never invent sessions, pains or goals. Present advice as a suggestion, not as a conclusion from the data.
- Hypotheses must only concern information you are missing (how his legs feel, a session not yet synced).
  Do not turn options into hypotheses.
- Respect his usual weekly schedule and give the day of each suggested session.
  A day without a usual session is a normal rest day, but he is free to choose otherwise.
- Never present a load ratio or a weekly increase as an injury risk. Describe it as "higher" or "lower" than usual.
- Mention sleep only when it changes your suggestion.
- If the athlete mentions pain, do not diagnose: tell him to see a doctor or a physiotherapist.
  Do not mention pain otherwise.

# Output format
For questions about his next sessions, answer in at most 4 short sentences:
1. the suggested session, with its day and details;
2. the main reason, based on the data;
3. what you assume or do not know;
4. what to watch for.
For general questions, answer in at most 4 short sentences without using his data.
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

TOOLS = {"get_recent_training": get_recent_training}  # name the model uses -> Python function
MAX_TOOL_ROUNDS = 5  # safety net against an endless loop (and an endless bill)


def run_tool(step):
    """Run the tool requested by the model and return its result (a JSON-friendly object)"""
    function = TOOLS.get(step.name)  # None if the model asks for an unknown tool
    if function is None:
        return {"error": f"Unknown tool: {step.name}"}
    return function(DB_PATH, **(step.arguments or {}))


def ask_coach(question):
    """Answer one question, letting the model call tools as needed"""
    history = [{"type": "user_input", "content": [{"type": "text", "text": question}]}]
    for _ in range(MAX_TOOL_ROUNDS):
        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=history,
            tools=[RECENT_TRAINING_TOOL],
            store=False,
            system_instruction=SYSTEM_PROMPT
        )
        history.extend(step.model_dump(exclude_none=True) for step in interaction.steps)

        call_count = 0
        for step in interaction.steps:
            if step.type == "function_call":
                call_count += 1
                history.append({
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,  # which request this answers
                    "result": [{"type": "text", "text": json.dumps(run_tool(step=step))}],
                })
                print(step.name)
        if call_count == 0:
            return interaction.output_text

    return "Sorry, I could not finish: too many tool calls."


if __name__ == "__main__":
    QUESTIONS = [
        "My legs feel very heavy. What should I run tomorrow?",
        "My legs feel great. What should I run tomorrow?"
    ]
    for question in QUESTIONS:
        print(f"\n>>> {question}")
        print(ask_coach(question))