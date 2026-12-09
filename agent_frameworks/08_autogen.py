"""
AutoGen (Microsoft) - the same math agent in each library.

AutoGen is built for many agents that talk to each other.
Here we use one AssistantAgent.

Run:  uv run --isolated --no-project --with autogen-agentchat --with 'autogen-ext[ollama]' python agent_frameworks/08_autogen.py
"""

import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.ollama import OllamaChatCompletionClient

model_client = OllamaChatCompletionClient(model="qwen3:8b")


# AutoGen accepts plain Python functions as tools.
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


agent = AssistantAgent(
    name="math_helper",
    model_client=model_client,
    tools=[add, multiply],
    system_message="Use the tools for every calculation.",
    reflect_on_tool_use=True,  # after a tool result, ask the model again to write the answer
    max_tool_iterations=5,     # allow more than one round of tool calls (the loop)
)


async def main():
    result = await agent.run(task="What is (3 + 4) multiplied by 5?")
    print(result.messages[-1].content)
    await model_client.close()


asyncio.run(main())
