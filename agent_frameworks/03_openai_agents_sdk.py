"""
OpenAI Agents SDK - the same math agent in each library.

Ollama speaks the same API format as OpenAI, so we point the OpenAI client at it.

Run:  uv run --isolated --no-project --with openai-agents python agent_frameworks/03_openai_agents_sdk.py
"""

from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)  # tracing sends data to OpenAI; we use no OpenAI account
ollama = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


@function_tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@function_tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


agent = Agent(
    name="Math Helper",
    instructions="Use the tools for every calculation.",
    model=OpenAIChatCompletionsModel(model="qwen3:8b", openai_client=ollama),
    tools=[add, multiply],
)

result = Runner.run_sync(agent, "What is (3 + 4) multiplied by 5?")
print(result.final_output)
