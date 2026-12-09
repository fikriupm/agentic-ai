"""
Semantic Kernel (Microsoft) - the same math agent in each library.

Semantic Kernel groups tools into "plugins": a class whose methods
are marked with @kernel_function. It is common in .NET and Azure apps.

Run:  uv run --isolated --no-project --with 'semantic-kernel[ollama]' python agent_frameworks/10_semantic_kernel.py
"""

import asyncio

from semantic_kernel.agents import ChatCompletionAgent
from semantic_kernel.connectors.ai.ollama import OllamaChatCompletion
from semantic_kernel.functions import kernel_function


class MathPlugin:
    @kernel_function(description="Add two numbers together.")
    def add(self, a: float, b: float) -> float:
        return a + b

    @kernel_function(description="Multiply two numbers together.")
    def multiply(self, a: float, b: float) -> float:
        return a * b


agent = ChatCompletionAgent(
    service=OllamaChatCompletion(ai_model_id="qwen3:8b"),
    name="MathHelper",
    instructions="Use the tools for every calculation.",
    plugins=[MathPlugin()],
)


async def main():
    response = await agent.get_response(messages="What is (3 + 4) multiplied by 5?")
    print(response.content)


asyncio.run(main())
