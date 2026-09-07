# tool decorator - register a function as a tool for the agent
# type hints - specify the input and output types for the tool (tells the agent what kind of data to expect - auto generates json schema for the tool)
# docstring - llm read thiss to decide when to use the tool. Clear description = accurate tool selection
# return type - tells the agent what kind of data to expect back from the tool. The agent will parse the output and use it in its reasoning.
# react - reason -> act -> observe -> reason -> act -> observe -> ... until the agent is confident it has the answer. The agent will then return the final answer to the user.

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool

load_dotenv()

# 1. Initialize the model
# model = init_chat_model("openai:gpt-4o")  # needs OpenAI billing credits
# model = init_chat_model(
#     "gemini-3.6-flash",
#     model_provider="google_genai",
#     api_key=os.getenv("GEMINI_API_KEY"),
# )
model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
)

# 2. Define your tools
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together. Use for multiplication operations."""
    return a * b

@tool
def divide(a: float, b: float) -> float:
    """Divide the first number by the second. Returns error if dividing by zero."""
    if b == 0:
        return "Error: Cannot divide by zero"
    return a / b

# 3. Create the LangChain Agent - that's it!
agent = create_agent(model, [multiply, divide])

# 4. Run it
result = agent.invoke({"messages": [
    ("user", "What is 15 multiplied by 8, then divided by 3?")
]})
print(result["messages"][-1].text)