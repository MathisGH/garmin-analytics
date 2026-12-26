"""
agent.py -- conversation between the user, the LLM and the coach tools.

Goal: let the model request a tool, run it locally and return the result to the model.

How: ask_coach() sends the question with the system prompt and the tool descriptions, runs
each tool the model requests (run_tool), sends the results back, and repeats until the
model answers (at most MAX_TOOL_ROUNDS rounds).
"""

import json
from datetime import date
from functools import lru_cache, partial
from typing import Any

from dotenv import load_dotenv
from google import genai

from src.coach.tools import get_recent_training, search_literature
from src.database import DB_PATH

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_PROMPT_TEMPLATE = """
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
  Never guess his data.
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

# Tools
- get_recent_training returns the athlete's own sessions and sleep. It has NO intensity breakdown
  (no heart-rate zones), so it cannot tell whether his training is polarized.
- search_literature returns research excerpts.
- If the question refers to the athlete's own training ("my sessions", "my training", "my week")
  AND to research, you MUST call both tools before answering.

# Research
- Every claim about research must come from the excerpts returned by search_literature.
  Never add findings from memory.
- Cite each claim as (source, pages), for example (oliveira2024_polarized_meta, p.2-2).
- If the excerpts do not answer the question, say so. Fragments made of numbers
  without sentences (tables) are not evidence you can interpret.
- If the athlete asks about something his data cannot show, say what is missing.
  Do not answer only with a definition.
- State only what an excerpt says about the topic of the question. If an excerpt describes another
  condition (for example a different type of training), do not transfer its conclusion to the question.
- If the excerpts do not cover the topic of the question, say so plainly and do not cite them as if
  they did. Cite only the (source, pages) pairs exactly as returned by the tool: never merge or invent pages.

# Output format
For questions about his next sessions, answer in at most 4 short sentences:
1. the suggested session, with its day and details;
2. the main reason, based on the data;
3. what you assume or do not know;
4. what to watch for.
For general questions that need no tool, answer in at most 4 short sentences.
For questions about research, answer in at most 5 short sentences, with a citation for each claim.
"""

def build_system_prompt(today: date) -> str:
    """The date is in the argument so the prompt is never out-of-date"""
    today_text = today.strftime("%A, %B %d, %Y")
    return SYSTEM_PROMPT_TEMPLATE.format(today=today_text)  # '.format' replace each {text} by a specific value

# The descriptions below are what the model reads to decide when to call each tool.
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

SEARCH_LITERATURE_TOOL = {
    "type": "function",
    "name": "search_literature",
    "description": (
        "Searches a library of scientific articles on running and endurance training science "
        "(for example training load, intensity, recovery, sleep, race preparation) "
        "and returns the 5 most relevant excerpts, each with its source and pages. "
        "Use it when the answer depends on what research says. "
        "Do not use it for the athlete's own sessions or sleep: use get_recent_training for that."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "What to look for, in English, written as keywords on the topic, "
                    "not as the athlete's question."
                ),
            },
        },
        "required": ["query"],
    },
}

# Created on first use, not at import (importing must not require an API key); lru_cache makes it created only once.
@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Return the Gemini client, created on first use (the API key is read from .env)."""
    load_dotenv()
    return genai.Client()


def search_literature_tool(query: str) -> list[dict[str, str]]:
    """Search the research library with the shared Gemini client (created on first use)."""
    return search_literature(get_client(), query)


TOOLS = {
    "get_recent_training": partial(get_recent_training, db_path=DB_PATH),
    "search_literature": search_literature_tool,
}  # name the model uses -> Python function
MAX_TOOL_ROUNDS = 5  # safety net against an endless loop (and an endless bill)


def run_tool(step: Any) -> dict[str, Any] | list[dict[str, Any]]:
    """Run the tool requested by the model and return its result (a JSON-friendly object)."""
    function = TOOLS.get(step.name)  # None if the model asks for an unknown tool
    if function is None:
        return {"error": f"Unknown tool: {step.name}"}
    try:
        return function(**(step.arguments or {}))
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        print(f"Tool {step.name} failed: {message}")
        return {"error": message}


def ask_coach(question: str) -> tuple[str, list[tuple[str, dict[str, Any] | None]]]:
    """Answer one question, letting the model call tools as needed.

    Return the answer and the list of (tool name, arguments) calls made. If the model
    still asks for tools after MAX_TOOL_ROUNDS rounds, return an apology message instead.
    """
    history = [{"type": "user_input", "content": [{"type": "text", "text": question}]}]
    tool_calls = []
    system_prompt = build_system_prompt(date.today())
    for _ in range(MAX_TOOL_ROUNDS):
        interaction = get_client().interactions.create(
            model=MODEL_NAME,
            input=history,
            tools=[RECENT_TRAINING_TOOL, SEARCH_LITERATURE_TOOL],
            store=False,
            system_instruction=system_prompt,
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
                tool_calls.append((step.name, step.arguments))
        if call_count == 0:
            return interaction.output_text, tool_calls

    return "Sorry, I could not finish: too many tool calls.", tool_calls


if __name__ == "__main__":
    QUESTIONS = [
        "My legs feel very heavy. What should I run tomorrow?",
        "My legs feel great. What should I run tomorrow?",
        "What does research say about polarized training for amateur runners?",
        "Look at my last sessions: is my recent training polarized, according to research?",
        "Based on my recent sessions and on research about training load progression, what should I do next week?",
    ]
    for question in QUESTIONS:
        answer, tool_calls = ask_coach(question)
        print(f"\n>>> {question}")
        print(answer)
        print(tool_calls)