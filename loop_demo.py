from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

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
question = "What is (3 + 4) multiplied by 5?"

# ------------------------------------------------
# WAY 1: We write the loop ourselves
# ------------------------------------------------
print("=== WAY 1: our own loop ===")
model_with_tools = model.bind_tools(tools)       # tell the model which tools exist
tools_by_name = {t.name: t for t in tools}
messages = [HumanMessage(question)]

while True:
    reply = model_with_tools.invoke(messages)    # step 1-2: ask the model
    messages.append(reply)
    if not reply.tool_calls:                     # step 4: no tool call -> final answer
        print("Final answer:", reply.text)
        break
    for call in reply.tool_calls:                # step 3: run each tool the model asked for
        result = tools_by_name[call["name"]].invoke(call["args"])
        print(f"Tool: {call['name']}({call['args']}) -> {result}")
        messages.append(ToolMessage(str(result), tool_call_id=call["id"]))

# ------------------------------------------------
# WAY 2: LangChain writes the loop for us
# ------------------------------------------------
print("\n=== WAY 2: create_agent ===")
agent = create_agent(model, tools=tools)
result = agent.invoke({"messages": [("user", question)]})
print("Final answer:", result["messages"][-1].text)
