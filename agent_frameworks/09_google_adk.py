"""
Google ADK (Agent Development Kit) - the same math agent in each library.

ADK is made for Gemini. LiteLlm lets it use other models, like Ollama.
An ADK Runner keeps each chat in a "session", so we must create one first.

Run:  uv run --isolated --no-project --with google-adk --with litellm python agent_frameworks/09_google_adk.py
"""

import asyncio

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types


# ADK accepts plain Python functions as tools.
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


agent = Agent(
    name="math_helper",
    model=LiteLlm(model="ollama_chat/qwen3:8b", think=False),  # without think=False, the reply shows Qwen3's thinking
    instruction="Use the tools for every calculation.",
    tools=[add, multiply],
)


async def main():
    runner = InMemoryRunner(agent=agent, app_name="math_app")
    session = await runner.session_service.create_session(app_name="math_app", user_id="me")
    question = types.Content(role="user", parts=[types.Part(text="What is (3 + 4) multiplied by 5?")])

    # The runner sends events: tool calls, tool results, and at the end the final answer.
    async for event in runner.run_async(user_id="me", session_id=session.id, new_message=question):
        if event.is_final_response():
            print(event.content.parts[0].text)


asyncio.run(main())
