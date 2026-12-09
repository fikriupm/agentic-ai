"""
LangGraph - the same math agent in each library.

LangGraph is the engine under LangChain's create_agent.
Here we build the loop ourselves as a graph:

    START -> model -> (tool call?) -> tools -> model -> ... -> END

Run:  .venv/bin/python agent_frameworks/02_langgraph.py
"""

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

model = init_chat_model("qwen3:8b", model_provider="ollama", reasoning=False)


@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


tools = [add, multiply]
model_with_tools = model.bind_tools(tools)


def call_model(state: MessagesState):
    """Node 1: ask the model. It answers or asks for a tool."""
    messages = [SystemMessage("Use the tools for every calculation.")] + state["messages"]
    return {"messages": [model_with_tools.invoke(messages)]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))                 # Node 2: run the tools
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)    # tool call -> "tools", else -> END
graph.add_edge("tools", "model")                         # after a tool, back to the model
agent = graph.compile()

result = agent.invoke({"messages": [("user", "What is (3 + 4) multiplied by 5?")]})
print(result["messages"][-1].text)
