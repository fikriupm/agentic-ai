"""
Langchain for AI Agents - Companion Code

This program demostrate:
- how an ai agent uses the react pattern (Reason -> Act -> Observe -> Reason -> Act -> Observe ...) to solve a problem
- how to build an agent using LangChain's create_agent() function

"""

# 0. load environment variables from .env file

import os
from dotenv import load_dotenv

load_dotenv() 

# 1. Initialize the model (the brain)
# this is LLM that will:
# - understand the user's request
# - decide which tool to use to solve the problem
# - generate the final answer to the user
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
)

# 2. Define your tools (hands to take action)
# tools allow agent to Do things instead of just thinking. Tools can be:
# - functions you write yourself
# - APIs you call
# tools must have:
# 1. clear name
# 2. clear description of what the tool does (docstring) - very important for the agent to select the right tool
# 3. type hints for input and output - tells the agent what kind of data to expect and generates a json schema for the tool
from langchain_core.tools import tool

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together. The agent will use this tool when it needs to perform addition operations."""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together. Use for multiplication operations."""
    return a * b

@tool
def divide(a: float, b: float) -> str:
    """Divide the first number by the second. Returns error if dividing by zero."""
    if b == 0:
        return "Error: Cannot divide by zero"
    return str(a / b)

@tool
def square_root(a: float) -> str:
    """Calculate the square root of a number. Returns error if input is negative."""
    if a < 0:
        return "Error: Cannot calculate square root of a negative number"
    return str(a ** 0.5)

# combine all tools into a list to pass to the agent
tools = [add, multiply, divide, square_root]

print("Tools defined:")
for tool in tools:
    print(f"- {tool.name}: {tool.description}")
print()

# 3. create the agent - the loop
# create_agent automatically builds the react loop for you. The agent will:
# 1. reason - LLM decides what to do
# 2. act - agent uses a tool to take action
# 3. observe - agent sees the result of the action
# 4. repeat until the agent is confident it has the answer
# u dont have to manually write the loop. framework does it

from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=tools,
    # agent_name="MathAgent",
    # agent_description="An AI agent that can perform basic math operations using the provided tools.",
)

# 4. run the agent
# this function sends a question to agent and print
# - the final answer
# - the internal execution trace (optional)

def run_agent(question: str):
    """Run the agent with a question and print the result and execution trace."""
    print(f"User: {question}")
    print("-" * 50)
    result = agent.invoke(
        {"messages": [("user", question)]}
    )

    print("Clean Agent Execution Trace:")
    print("-" * 50)

    step = 1

    for msg in result["messages"]:

        # 1. Human message = original user question
        if msg.type == "human":
            print(f"{step}. User asked:")
            print(f"    {msg.content}")
            step += 1

        # 2. AI message with tool_calls = agent decided to use a tool
        elif msg.type == "ai" and getattr(msg, "tool_calls", None):
            for tool_call in msg.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"{step}. Agent decision:")
                print(f"    I need to use the tool: {tool_name}")
                print(f"    Tool input: {tool_args}")
                step += 1

        # 3. Tool message = result returned by the tool
        elif msg.type == "tool":
            print(f"{step}. Tool observation:")
            print(f"    Tool returned: {msg.content}")
            step += 1

        # 4. Final AI message = agent's final answer to the user
        elif msg.type == "ai" and msg.content:
            print(f"{step}. Agent final answer:")
            print(f"    {msg.text}")
            step += 1

    print("-" * 50)

# ----------------------------------------------------
# TEST CASES - Watch the agent in action!
# ----------------------------------------------------

# 1. Simple case -> single tool call
# Agent should directly use "add"
run_agent("What is 42 + 58?")


# 2. Medium complexity -> multiple steps
# Agent must:
#   multiply -> then divide
run_agent("What is 15 multiplied by 8, then divided by 3?")


# 3. Complex reasoning -> planning required
# Agent must:
#   step 1: calculate area
#   step 2: calculate square root
run_agent(
    "I have a rectangle with width 12 and height 7. "
    "What is its area, and what is the square root of that area?"
)


# 4. Edge case -> error handling
# Agent should handle divide-by-zero gracefully
run_agent("What is 100 divided by 0?")

#final mesage
print(" agent demo complete! next try 03_search_agent.py")