"""
PydanticAI - the same math agent in each library.

Run:  PYDANTIC_AI_NO_BANNER=1 uv run --isolated --no-project --with 'pydantic-ai-slim[openai]' python agent_frameworks/04_pydantic_ai.py
"""

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OpenAIChatModel("qwen3:8b", provider=OllamaProvider(base_url="http://localhost:11434/v1"))

agent = Agent(model, instructions="Use the tools for every calculation.")


@agent.tool_plain
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@agent.tool_plain
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


result = agent.run_sync("What is (3 + 4) multiplied by 5?")
print(result.output)
