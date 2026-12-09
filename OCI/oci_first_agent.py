"""
==============================================================================
OCI Enterprise AI Agents - Your First Agent (OCI Responses API)
==============================================================================
Companion code for the "OCI Enterprise AI Agents - Beginner Course"

Same 4 math tools and test cases as the LangChain demo - but here the
OCI Responses API IS the agentic loop. We build the loop by hand once,
so you can SEE what frameworks like LangChain do for you behind the scenes.

Authentication (one-time setup):
  The video uses an API key (Method 1). A Free Trial cannot create one
  (api-key-count limit = 0), so this file uses Method 2: OCI IAM.
  Your OCI login signs each request, so there is no key to keep secret.
  1. OCI Console → Generative AI → Projects → your project → copy OCID
  2. Put it in .env:  OCI_GENAI_PROJECT_ID=ocid1.generativeaiproject.oc1.ap-singapore-1....
  3. Log in:  .venv/bin/oci session authenticate --profile-name DEFAULT

Run:  uv run --isolated --no-project --with oci-genai-auth --with openai --with python-dotenv python OCI/oci_first_agent.py

Reference:
  https://docs.oracle.com/en-us/iaas/Content/generative-ai/agents.htm
==============================================================================
"""

import httpx
from openai import OpenAI
import os
import json
import math
from dotenv import load_dotenv
from oci_genai_auth import OciSessionAuth

# ── Load .env ───────────────────────────────────────────────────────────────
#      The video loads a .env next to this script. Ours is in the project root;
#      load_dotenv() searches the parent folders and finds it.
load_dotenv()


# ── Configuration ───────────────────────────────────────────────────────────
#      "Three things make this point at OCI instead of OpenAI: the region in
#       the URL, the model name, and your project OCID. Change these to yours."

OCI_REGION = "ap-singapore-1"          # the video uses us-chicago-1

OCI_BASE_URL = (
    f"https://inference.generativeai.{OCI_REGION}"
    f".oci.oraclecloud.com/openai/v1"
)

MODEL = "google.gemini-2.5-flash-lite"  # the video uses openai.gpt-oss-120b; Singapore has only Gemini

# OCI Console → Generative AI → Projects → your project → copy OCID
OCI_PROJECT_ID = os.getenv("OCI_GENAI_PROJECT_ID")


# ── Create the Client ───────────────────────────────────────────────────────
#      "Here's the trick - it's the standard OpenAI client, but we swap in
#       OCI's base_url and pass our project header. Same SDK, different backend."
def create_client():
    if not OCI_PROJECT_ID:
        print("ERROR: Set OCI_GENAI_PROJECT_ID in your .env file.")
        exit(1)

    return OpenAI(
        api_key="not-used",  # Method 2: OciSessionAuth signs the request instead
        base_url=OCI_BASE_URL,
        default_headers={"OpenAI-Project": OCI_PROJECT_ID},
        http_client=httpx.Client(auth=OciSessionAuth(profile_name="DEFAULT")),
    )


# =============================================================================
# STEP 1: Define the Math Tools
# =============================================================================
#      "An agent is only as useful as its tools. These are 4 plain Python
#       functions - the actual work happens here."

def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b

def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b

def divide(a: float, b: float) -> str:
    """Divide the first number by the second."""
    if b == 0:
        return "Error: Cannot divide by zero"   # graceful, not a crash
    return str(a / b)

def square_root(number: float) -> str:
    """Calculate the square root of a number."""
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


#      "The model never SEES this Python at runtime - it only knows the tools
#       we declare to it. So we describe each one as JSON: its name, what it
#       does, and its inputs. That JSON is the contract the model uses to
#       request a call, and the API uses to check the arguments. In LangChain
#       the @tool decorator generated this JSON for you - here we write it out."

MATH_TOOLS = [
    {
        "type": "function",
        "name": "add",
        "description": "Add two numbers together. Use for addition operations.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "type": "function",
        "name": "multiply",
        "description": "Multiply two numbers together. Use for multiplication operations.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "type": "function",
        "name": "divide",
        "description": "Divide the first number by the second. Returns an error if dividing by zero.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "Number to divide"},
                "b": {"type": "number", "description": "Number to divide by"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "type": "function",
        "name": "square_root",
        "description": "Calculate the square root of a number. Returns an error if the number is negative.",
        "parameters": {
            "type": "object",
            "properties": {
                "number": {"type": "number", "description": "The number"},
            },
            "required": ["number"],
        },
    },
]

#      "One small bridge: the model returns a tool NAME as text. This map
#       turns that name back into the real Python function to call."
TOOL_DISPATCH = {
    "add": add,
    "multiply": multiply,
    "divide": divide,
    "square_root": square_root,
}


# =============================================================================
# STEP 2: The Agent Loop  ← the heart of the demo
# =============================================================================
#      "This is what an 'agent' really is. The model doesn't do math - it
#       decides WHICH tool to call. We run the tool, hand the answer back, and
#       let it decide again. We repeat until it stops asking for tools.
#       LangChain hides this loop. Today we build it ourselves."
def run_agent(client, question: str):
    print(f"User: {question}")
    print("-" * 50)

    # First call: send the question + the tools the model is allowed to use.
    response = client.responses.create(
        model=MODEL,
        input=question,
        tools=MATH_TOOLS,
    )

    iteration = 0
    while True:
        iteration += 1

        # Did the model ask to call any tools this round?
        tool_calls = [item for item in response.output
                      if item.type == "function_call"]

        # No tool calls means the model is finished - print its final answer.
        if not tool_calls:
            print(f"Agent: {response.output_text}")
            break

        #      "The model asked for a tool. We run it for real, right here."
        tool_results = []
        for tc in tool_calls:
            func = TOOL_DISPATCH.get(tc.name)
            args = json.loads(tc.arguments)
            result = func(**args)
            print(f"  Step {iteration}: {tc.name}({args}) → {result}")

            # Package the result so the model can read it on the next round.
            tool_results.append({
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": str(result),
            })

        #      "Feed the results back. previous_response_id lets OCI remember
        #       the conversation so far - no need to resend everything."
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input=tool_results,
            tools=MATH_TOOLS,
        )

    print("=" * 50)
    print()


# =============================================================================
# EXAMPLE 1: Simple Chat (no tools)
# =============================================================================
#      "Before tools, the simplest possible call: text in, text out. Proves
#       our connection to OCI works."
def simple_chat_example(client):
    print("=" * 60)
    print("EXAMPLE 1: Simple Chat (no tools)")
    print("=" * 60)

    response = client.responses.create(
        model=MODEL,
        input="Explain what an AI agent is in 3 sentences, "
              "using a simple analogy.",
    )
    print(f"\n{response.output_text}\n")


# =============================================================================
# EXAMPLE 2: Agent with Math Tools (the loop)
# =============================================================================
def math_agent_example(client):
    print("=" * 60)
    print("EXAMPLE 2: Agent with Math Tools")
    print("=" * 60)

    # Simple: single tool call
    run_agent(client, "What is 42 + 58?")

    # Medium: multiple tool calls in sequence
    run_agent(client, "What is 15 multiplied by 8, then divided by 3?")

    # Complex: multi-step reasoning
    run_agent(
        client,
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?",
    )

    # Edge case: error handling
    run_agent(client, "What is 100 divided by 0?")


if __name__ == "__main__":
    client = create_client()
    simple_chat_example(client)
    math_agent_example(client)
