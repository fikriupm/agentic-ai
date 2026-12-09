"""
Your First Agent - the same loop as oci_first_agent.py, on Ollama (free)
=========================================================================
The Free Trial blocks every OCI Generative AI model (limits = 0),
so this copy runs the same hand-written loop on your Mac.

The tools (MATH_TOOLS, TOOL_DISPATCH) come from oci_first_agent.py.
Only two things change:
  1. The client points at Ollama, not OCI.
  2. The loop sends the whole history each round.
     OCI remembers the conversation with previous_response_id.
     Ollama does not (it ignores previous_response_id), so we keep the history ourselves.

Run:  uv run --isolated --no-project --with oci-genai-auth --with openai --with python-dotenv python OCI/oci_first_agent_ollama.py
"""

import json

from openai import OpenAI

from oci_first_agent import MATH_TOOLS, TOOL_DISPATCH

MODEL = "qwen3:8b"
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def run_agent(question: str):
    print(f"User: {question}")
    print("-" * 50)

    # The history starts with the question. It grows every round.
    history = [{"role": "user", "content": question}]
    response = client.responses.create(model=MODEL, input=history, tools=MATH_TOOLS)

    iteration = 0
    while True:
        iteration += 1

        tool_calls = [item for item in response.output if item.type == "function_call"]

        if not tool_calls:
            print(f"Agent: {response.output_text}")
            break

        for tc in tool_calls:
            func = TOOL_DISPATCH.get(tc.name)
            args = json.loads(tc.arguments)
            result = func(**args)
            print(f"  Step {iteration}: {tc.name}({args}) → {result}")

            # Add the model's tool request AND our result to the history.
            # With OCI, previous_response_id does this for us.
            history.append(tc.model_dump(exclude_none=True))
            history.append({
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": str(result),
            })

        # Send the whole history again, not only the new results.
        response = client.responses.create(model=MODEL, input=history, tools=MATH_TOOLS)

    print("=" * 50)
    print()


if __name__ == "__main__":
    run_agent("What is 42 + 58?")
    run_agent("What is 15 multiplied by 8, then divided by 3?")
    run_agent(
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?"
    )
    run_agent("What is 100 divided by 0?")
