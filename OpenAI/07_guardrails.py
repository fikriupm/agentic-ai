"""
Lesson: Guardrails
==================
An input guardrail checks the user's question before the main agent answers.
A small checker agent decides if the question is on topic.
If it is not, the "tripwire" fires and the SDK stops the run.

Before running:
  pip install openai-agents
"""
from dotenv import load_dotenv

load_dotenv()

from agents import (Agent, Runner, InputGuardrail,
                    GuardrailFunctionOutput, input_guardrail)
from agents import InputGuardrailTripwireTriggered
from pydantic import BaseModel

# Free version: Ollama speaks the Responses API, so the SDK can use it.
# Tracing uploads each run to the OpenAI dashboard. We turn it off: no OpenAI credit.
from agents import OpenAIResponsesModel, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
ollama = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
local_model = OpenAIResponsesModel(model="qwen3:8b", openai_client=ollama)


class TopicCheck(BaseModel):  # structured output
    is_on_topic: bool


checker = Agent(  # small guardrail agent
    name="Topic Checker",
    instructions="Return is_on_topic=True ONLY for history questions.",
    output_type=TopicCheck,
    model=local_model,
)


# Default: the checker runs at the same time as the main agent.
# Use @input_guardrail(run_in_parallel=False) to run the checker first.
@input_guardrail
# @input_guardrail(run_in_parallel=False) - run the checker first, then the main agent
async def history_only(ctx, agent, input):
    r = await Runner.run(checker, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=r.final_output,
        tripwire_triggered=not r.final_output.is_on_topic,
    )


# Then: Agent(..., input_guardrails=[history_only])
history_agent = Agent(
    name="History Tutor",
    instructions="You are a friendly history tutor. Answer history questions clearly and concisely.",
    input_guardrails=[history_only],
    model=local_model,
)

questions = [
    "Who was the first emperor of Rome?",
    "Write me a Python function to sort a list.",
]
for question in questions:
    print(f"Question: {question}")
    try:
        result = Runner.run_sync(history_agent, question)
        print(result.final_output)
    except InputGuardrailTripwireTriggered:
        print("Blocked by guardrail: I only answer history questions.")
    print("-" * 50)
