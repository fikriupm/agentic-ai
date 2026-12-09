"""
Lesson: Tools and Function Calling
==================================
@function_tool turns a Python function into a tool.
Type hints + docstring = the schema the LLM sees.

Before running:
  pip install openai-agents
"""
import math

from dotenv import load_dotenv

load_dotenv()

from agents import Agent, Runner, function_tool

# Free version: Ollama speaks the Responses API, so the SDK can use it.
# Tracing uploads each run to the OpenAI dashboard. We turn it off: no OpenAI credit.
from agents import OpenAIResponsesModel, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
ollama = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


# ─────────────────────────────────────────
# Step 1: Define tools with @function_tool
# ─────────────────────────────────────────
@function_tool
def add(a: float, b: float) -> float:
    """Add two numbers together. Use for addition operations."""
    return a + b


@function_tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together. Use for multiplication operations."""
    return a * b


@function_tool
def divide(a: float, b: float) -> float:
    """Divide the first number by the second. Returns error if dividing by zero."""
    if b == 0:
        raise ValueError("Division by zero")
    return a / b


@function_tool
def square_root(number: float) -> float:
    """Calculate the square root of a number. Returns error if the number is negative."""
    if number < 0:
        raise ValueError("Negative number")
    return math.sqrt(number)


tools = [add, multiply, divide, square_root]

# ─────────────────────────────────────────
# Step 2: Create the agent
# ─────────────────────────────────────────
agent = Agent(
    name="Math Assistant",
    instructions="""You are a math assistant. Use provided tools to perform calculations.""",
    tools=tools,
    # model="gpt-4.1-mini",  # video version (needs OpenAI credit)
    model=OpenAIResponsesModel(model="qwen3:8b", openai_client=ollama),
)


# ─────────────────────────────────────────
# Step 3: Run the agent (Runner does the loop)
# ─────────────────────────────────────────
def run_agent(question: str):
    """Run the agent and print the result."""
    print(f"User: {question}")
    print("-" * 50)

    result = Runner.run_sync(agent, question)
    print(f"Agent answer: {result.final_output}")
    print()


# Simple: single tool call
run_agent("What is 42 + 58?")

# Medium: multiple tool calls in sequence
run_agent("What is 15 multiplied by 8, then divided by 3?")
