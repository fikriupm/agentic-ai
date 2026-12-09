"""
CrewAI - the same math agent in each library.

CrewAI thinks in teams: each Agent has a role and a goal,
each Task says what to do, and a Crew runs the tasks.
Here the team has only one member.

CrewAI sends usage data (telemetry) by default. The two variables turn it off.

Run:  CREWAI_DISABLE_TELEMETRY=true OTEL_SDK_DISABLED=true uv run --isolated --no-project --with crewai python agent_frameworks/07_crewai.py
"""

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool

llm = LLM(model="ollama/qwen3:8b", base_url="http://localhost:11434")


@tool("add")
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool("multiply")
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


math_helper = Agent(
    role="Math Helper",
    goal="Answer math questions correctly.",
    backstory="You use the tools for every calculation.",
    tools=[add, multiply],
    llm=llm,
)

task = Task(
    description="What is (3 + 4) multiplied by 5?",
    expected_output="One sentence with the result.",
    agent=math_helper,
)

result = Crew(agents=[math_helper], tasks=[task]).kickoff()
print(result.raw)
