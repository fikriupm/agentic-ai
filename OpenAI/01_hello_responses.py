"""
Lesson: Your First Responses API Call
=====================================
This is the simplest possible call to the OpenAI Responses API.
No messages array, no roles - just pass a string and get a response.

Before running:
  pip install openai

"""
import os
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI

# Video version (needs OpenAI credit). It reads OPENAI_API_KEY from your environment automatically.
# client = OpenAI()
# MODEL = "gpt-5.5"

# Free version: Ollama speaks the same Responses API on your Mac.
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"

# ─────────────────────────────────────────
# The simplest Responses API call
# ─────────────────────────────────────────
response = client.responses.create(
    model=MODEL,                                       # Which model to use
    input="Explain what an AI agent is in one paragraph.",  # Just a string!
)

# .output_text is a handy shortcut to get the text response
print("=" * 60)
print("RESPONSE:")
print("=" * 60)
print(response.output_text)
print()

# ─────────────────────────────────────────
# You can also pass messages (like Chat Completions)
# ─────────────────────────────────────────
response2 = client.responses.create(
    model=MODEL,
    instructions="You are a helpful teacher who explains things simply.",  # System prompt
    input=[
        {"role": "user", "content": "What is the difference between an agent and a chatbot?"}
    ],
)

print("=" * 60)
print("RESPONSE WITH INSTRUCTIONS:")
print("=" * 60)
print(response2.output_text)
