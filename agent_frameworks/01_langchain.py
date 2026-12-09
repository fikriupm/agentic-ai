"""
LangChain - the same math agent in each library.

Run:  .venv/bin/python agent_frameworks/01_langchain.py
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

model = init_chat_model("qwen3:8b", model_provider="ollama", reasoning=False)


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


agent = create_agent(
    model,
    tools=[add, multiply],
    system_prompt="Use the tools for every calculation.",
)

result = agent.invoke({"messages": [("user", "What is (3 + 4) multiplied by 5?")]})
print(result["messages"][-1].text)
