"""
Lesson: Your First Agent
========================
The Agents SDK makes it incredibly easy to build agents.
Just define an Agent with a model, name, and instructions, then run it.

Before running:
  pip install openai-agents
  export OPENAI_API_KEY="sk-..."
"""
from dotenv import load_dotenv

load_dotenv()

from agents import Agent, Runner

# Free version: Ollama speaks the Responses API, so the SDK can use it.
# Tracing uploads each run to the OpenAI dashboard. We turn it off: no OpenAI credit.
from agents import OpenAIResponsesModel, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
ollama = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# ─────────────────────────────────────────
# Step 1: Define an Agent
# ─────────────────────────────────────────
# An Agent needs:
#   - name: a label for identification and tracing
#   - instructions: the system prompt that defines behavior
#   - model: LLM
agent = Agent(
    name="History Tutor",
    instructions="""You are a friendly history tutor.
    You answer history questions clearly and concisely.
    Always include an interesting fun fact in your answers.""",
    # model="gpt-5.5",  # video version (needs OpenAI credit)
    model=OpenAIResponsesModel(model="qwen3:8b", openai_client=ollama),
)

# ─────────────────────────────────────────
# Step 2: Run the Agent
# ─────────────────────────────────────────
# Runner.run_sync() is the synchronous way to execute an agent.
# (There's also an async version: await Runner.run())
print("--- Question 1 ---")
result = Runner.run_sync(agent, "Who was the first president of the United States?")
print(result.final_output)
print()

# ─────────────────────────────────────────
# Run it again with a different question
# ─────────────────────────────────────────
print("--- Question 2 ---")
result2 = Runner.run_sync(agent, "What caused World War I?")
print(result2.final_output)
print()


print("You just built and ran your first agents!")
# print("   Check your traces at: https://platform.openai.com → Dashboard → Traces")  # tracing is off
