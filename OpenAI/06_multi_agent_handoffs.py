"""
Lesson: Building a Multi-Agent System with Handoffs
===================================================
A triage agent reads each question and hands it off to the right specialist.
The specialist takes over and gives the final answer.

Before running:
  pip install openai-agents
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
local_model = OpenAIResponsesModel(model="qwen3:8b", openai_client=ollama)

# Step 1: Define specialist agents. Each specialist is good at one thing.
# handoff_description helps the triage agent know WHEN to delegate.
# The video gives the specialists no model, so they use the SDK default (an OpenAI model).
# We give each one the local model.
math_agent = Agent(
    name="Math Tutor",
    handoff_description="Specialist for math questions, calculations, and equations.",
    instructions="""You are an expert math tutor.
    Explain math step by step with worked examples.
    Use simple language that beginners can understand.""",
    model=local_model,
)

history_agent = Agent(
    name="History Tutor",
    handoff_description="Specialist for history questions and historical events.",
    instructions="""You are an expert history tutor.
    Answer history questions with key facts and context.
    Include interesting stories to make history come alive.""",
    model=local_model,
)

# Step 2: Define the triage agent. The triage agent routes questions to the right specialist.
triage_agent = Agent(
    name="Triage Agent",
    instructions="""You are a helpful homework assistant.
    Your job is to route each question to the right specialist tutor.
    - Math questions → Math Tutor
    - History questions → History Tutor
    - Science questions → Science Tutor
    If a question doesn't fit any category, do your best to answer it yourself.""",
    handoffs=[math_agent, history_agent],
    # model="gpt-4.1",  # video version (needs OpenAI credit)
    model=local_model,
)

# Step 3: Test with different questions
questions = [
    "What is 15% of 240?",
    "Who built the Great Wall of China and why?",
    "How does photosynthesis work?",
]
for question in questions:
    print(f"Question: {question}")
    result = Runner.run_sync(triage_agent, question)
    # The video cuts off here. last_agent is the agent that gave the final answer.
    print(f"Answered by: {result.last_agent.name}")
    print(result.final_output)
    print("-" * 50)
