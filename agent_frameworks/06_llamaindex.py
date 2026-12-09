"""
LlamaIndex - the same math agent in each library.

LlamaIndex is best known for search over your own documents (RAG).
Its agents can use those search tools next to normal tools like these.

Run:  uv run --isolated --no-project --with llama-index-core --with llama-index-llms-ollama python agent_frameworks/06_llamaindex.py
"""

import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.ollama import Ollama

llm = Ollama(model="qwen3:8b", request_timeout=120, thinking=False)


# LlamaIndex accepts plain Python functions as tools.
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


agent = FunctionAgent(
    tools=[add, multiply],
    llm=llm,
    system_prompt="Use the tools for every calculation.",
)


async def main():
    result = await agent.run("What is (3 + 4) multiplied by 5?")
    print(result)


asyncio.run(main())
