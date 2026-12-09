"""
smolagents (Hugging Face) - the same math agent in each library.

A CodeAgent does not send JSON tool calls. It writes small Python code
that calls the tools, for example: result = multiply(add(3, 4), 5)

Run:  uv run --isolated --no-project --with 'smolagents[litellm]' python agent_frameworks/05_smolagents.py
"""

from smolagents import CodeAgent, LiteLLMModel, tool

model = LiteLLMModel(model_id="ollama_chat/qwen3:8b", api_base="http://localhost:11434")


# smolagents reads the "Args:" part of the docstring to describe each argument.
@tool
def add(a: float, b: float) -> float:
    """Add two numbers together.

    Args:
        a: The first number.
        b: The second number.
    """
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together.

    Args:
        a: The first number.
        b: The second number.
    """
    return a * b


agent = CodeAgent(tools=[add, multiply], model=model, verbosity_level=0)

result = agent.run("What is (3 + 4) multiplied by 5? Use the tools for every calculation.")
print(result)
