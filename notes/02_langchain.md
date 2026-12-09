# 2. LangChain for AI Agents (5% of the exam)

Concepts evaluated:

1. Describe LangChain core abstractions: chat models, prompts, tools, and agents and the role each plays in agent construction.
2. Apply LangChain tools, prompts, and chains to build an AI agent.
3. Explain the reasoning and tool execution flow within a LangChain agent.

Source: the official exam guide "1Z0-1157-26: Agentic AI Foundations Associate".

Versions in this project's `.venv`: langchain 1.4.0, langchain-core 1.6.1, langgraph 1.2.11.

---

## 2.1 Core abstractions

### Why LangChain exists

Each model provider has its own API. LangChain gives one interface for all of them.
You write the agent once. To change the provider, you change one string.

### The four abstractions

| Abstraction | What it is | Role in agent construction | Main LangChain name | Input → output |
|---|---|---|---|---|
| Chat model | The LLM. It reads messages and writes a reply. | The brain. It reasons and chooses the tools. | `init_chat_model(...)` | list of messages → `AIMessage` |
| Prompt | A reusable message with blanks (`{placeholders}`) | The instructions. They set the role, the rules and the goal. | `PromptTemplate`, `ChatPromptTemplate`, `system_prompt` | values → string or list of messages |
| Tool | A Python function that the model can ask to run | The hands. Tools get data and do actions. | `@tool` decorator | arguments → result |
| Agent | A model + tools + a loop. The model decides the steps. | The orchestrator. It runs the loop that connects the other three. | `create_agent(...)` | `{"messages": [...]}` → all messages, with the final answer last |

Two more parts you will see with them:

| Part | What it is | Name |
|---|---|---|
| Output parser | Takes the clean value out of the model reply | `StrOutputParser()` returns only the text |
| Memory | The stored conversation, sent again on each call | `InMemoryChatMessageHistory` |

### Chat model

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("qwen3:8b", model_provider="ollama", reasoning=False)
reply = model.invoke("What is LangChain in one sentence?")
print(reply.content)   # the text of the AIMessage
```

- `init_chat_model` is the single entry point for all providers (OpenAI, Google, Ollama and others).
- Settings such as `temperature` and `max_tokens` go in the same call.
- `.invoke()` is the standard "run it" method. All LangChain parts have it.
- The model is stateless. It forgets everything between calls, unless you send the history again.

The same method names work on models, prompts, chains and agents (the "Runnable" interface):

| Method | Use |
|---|---|
| `invoke(x)` | One input, one output |
| `ainvoke(x)` | The same, async (needed for MCP tools, see Topic 3) |
| `stream(x)` | Output in parts, as it is made |
| `batch([x1, x2])` | Many inputs at once |

### Messages (what a chat model reads)

| Message class | Role | Who writes it |
|---|---|---|
| `SystemMessage` | system | The developer. Sets the behaviour and rules. |
| `HumanMessage` | human / user | The user |
| `AIMessage` | ai | The model. It holds text, or `tool_calls`, or both. |
| `ToolMessage` | tool | Your code or the agent. It holds a tool result and the `tool_call_id`. |

### Prompts

| Template | Returns | Use when |
|---|---|---|
| `PromptTemplate` | One string | A simple text prompt |
| `ChatPromptTemplate` | A list of messages with roles | Chat models (the normal case) |

```python
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful coding assistant. Keep answers short."),
    ("placeholder", "{history}"),          # old messages go here (memory)
    ("human", "Explain {concept} with a simple Python example."),
])
messages = chat_template.format_messages(concept="list comprehensions", history=[])
```

- `{concept}` is a blank. You fill it at run time.
- `("placeholder", "{history}")` is a slot for a list of past messages.
- Import path: in LangChain 1.x, use `langchain_core.prompts`. The old `langchain.prompts` module does not exist in langchain 1.4.

### Tools

```python
from langchain_core.tools import tool

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b
```

`@tool` makes the tool definition for you from the function:

| Part of the function | Becomes | Checked output for `add` |
|---|---|---|
| Function name | Tool name | `add` |
| Docstring | Tool description (the model reads this to choose the tool) | `Add two numbers together.` |
| Type hints | Argument JSON schema | `{'a': {'type': 'number'}, 'b': {'type': 'number'}}` |

Rules for good tools:

- Write a clear docstring. A vague description gives wrong tool choices.
- Use type hints. Without them, the schema has no types.
- Return an error message, not a crash. Example: `divide` returns `"Error: Cannot divide by zero"`. The model reads it and tells the user.

### Agents

```python
from langchain.agents import create_agent

agent = create_agent(
    model,
    tools=[add, multiply],
    system_prompt="Use the tools for every calculation.",
)
result = agent.invoke({"messages": [("user", "What is (3 + 4) multiplied by 5?")]})
print(result["messages"][-1].text)
```

| `create_agent` parameter | What it does |
|---|---|
| `model` | The chat model (the brain) |
| `tools` | The list of tools the model may call |
| `system_prompt` | The instructions (the system message) |
| `middleware` | Hooks that run around model calls or tool calls (see 2.2) |
| `response_format` | Asks for a structured final answer |
| `checkpointer` | Saves the conversation between calls (memory) |

- `create_agent` returns a LangGraph graph (`CompiledStateGraph`). LangChain agents run on LangGraph.
- Input and output are a dict with a `"messages"` list. The last message is the final answer.
- Older names you may see: `AgentExecutor` and `create_react_agent` (from `langgraph.prebuilt`). `create_agent` replaces them in LangChain 1.x.

### In this project

| File | Shows |
|---|---|
| [core_building_block.py](../core_building_block.py) | Model, `PromptTemplate`, `ChatPromptTemplate`, chain, memory |
| [demo.py](../demo.py) | The shortest agent: 2 tools + `create_agent` |
| [first_agent.py](../first_agent.py) | 4 tools, `create_agent`, and a printed trace of every step |
| [agent_frameworks/01_langchain.py](../agent_frameworks/01_langchain.py) | `create_agent` with `system_prompt` on Ollama |

---

## 2.2 Apply tools, prompts and chains to build an agent

### Chains (LCEL)

A chain connects parts with the pipe `|`. The output of each part goes into the next part, from left to right.
LCEL means LangChain Expression Language.

```python
from langchain_core.output_parsers import StrOutputParser

chain = chat_template | model | StrOutputParser()
result = chain.invoke({"concept": "for loops", "history": []})
```

Flow: the prompt fills the blanks → the model replies → the parser returns only the text.

### Chain vs agent

| | Chain | Agent |
|---|---|---|
| Who decides the steps | The developer (fixed order) | The model, at run time |
| Uses tools | Only if you put them in a fixed place | The model chooses which tool and when |
| Number of model calls | Fixed | Varies. It loops until done. |
| Same as (Topic 1) | A workflow | An agent |
| Use when | The steps are always the same: summarize, translate, extract | The steps change from question to question |

### Memory

The model forgets between calls. To "remember", you send the old messages again.

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

memory = InMemoryChatMessageHistory()
memory.add_message(HumanMessage(content="My name is Alex."))
memory.add_message(AIMessage(content="Nice to meet you, Alex!"))

chat_with_memory = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor. Use the conversation history."),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])
chain_with_memory = chat_with_memory | model | StrOutputParser()
chain_with_memory.invoke({"history": memory.messages, "question": "What was my name again?"})
# The model answers "Alex", because the old messages are in the prompt.
```

`ConversationBufferMemory` is the old way. It is deprecated.

### Build an agent: 4 steps

| Step | Code | Part |
|---|---|---|
| 1. Pick the model | `init_chat_model(...)` | Chat model |
| 2. Write the tools | `@tool` functions with docstrings and type hints | Tools |
| 3. Give instructions | `system_prompt="..."` in `create_agent` | Prompt |
| 4. Build and run | `create_agent(model, tools, ...)` then `.invoke({"messages": [...]})` | Agent |

### Middleware: change what happens around a tool call

Middleware is a hook that runs around each model call or tool call.
Example from this project: when a tool returns nothing, a small model guesses an answer. The hook puts a clear sentence in the empty result.

```python
from langchain.agents.middleware import wrap_tool_call

@wrap_tool_call
async def explain_empty_result(request, handler):
    result = await handler(request)          # run the real tool
    if not result.content:
        result.content = "The tool returned no data (empty list)."
    return result

agent = create_agent(model, tools=tools, middleware=[explain_empty_result])
```

Source: [mcp_tutorial/02_oci_usage_mcp_agent.py:70-75](../mcp_tutorial/02_oci_usage_mcp_agent.py#L70-L75). Middleware is a good place for guardrails (Topic 1.4).

---

## 2.3 The reasoning and tool execution flow

### The loop inside `create_agent`

```
 user question
      |
      v
 +-----------+   AIMessage with tool_calls   +-------------+
 |   MODEL   | ----------------------------> |  RUN TOOLS  |
 | (reason)  | <---------------------------- |  (act)      |
 +-----------+   ToolMessage with result     +-------------+
      |                (observe)
      | AIMessage with no tool_calls
      v
 final answer
```

1. The agent sends the messages and the tool schemas to the model.
2. The model reasons. It replies with an `AIMessage`.
3. If the `AIMessage` has `tool_calls`, the agent runs each tool. It adds one `ToolMessage` for each result.
4. The agent sends all messages to the model again. Go back to step 2.
5. If the `AIMessage` has no `tool_calls`, it is the final answer. The loop stops.

This is ReAct (Topic 1.3): Reason → Act → Observe, repeated.

### The message list for "What is 15 multiplied by 8, then divided by 3?"

| # | Message | Content |
|---|---|---|
| 1 | `HumanMessage` | "What is 15 multiplied by 8, then divided by 3?" |
| 2 | `AIMessage` | `tool_calls=[{name: "multiply", args: {a: 15, b: 8}, id: "call_1"}]` |
| 3 | `ToolMessage` | `"120.0"`, `tool_call_id="call_1"` |
| 4 | `AIMessage` | `tool_calls=[{name: "divide", args: {a: 120, b: 3}, id: "call_2"}]` |
| 5 | `ToolMessage` | `"40.0"`, `tool_call_id="call_2"` |
| 6 | `AIMessage` | "15 × 8 = 120, and 120 ÷ 3 = 40." (no tool_calls → stop) |

- A tool call has 3 fields: `name`, `args` and `id`.
- The `ToolMessage` has the same `tool_call_id`. This links each result to its request.
- One `AIMessage` can hold several tool calls. The agent runs them all, then calls the model again.
- [first_agent.py:107-136](../first_agent.py#L107-L136) prints this list as a step-by-step trace.

### Who does what

| Job | Done by |
|---|---|
| Choose the tool and the arguments | The model |
| Run the Python function | The agent (LangChain code), never the model |
| Add the result to the messages | The agent |
| Decide to stop | The model (it stops asking for tools) |
| Stop a loop that never ends | The recursion limit |

Recursion limit: pass it with `agent.invoke(..., config={"recursion_limit": 10})`.
The default in LangGraph 1.2.11 is 10007 (older versions used 25). Set your own value for safety.

### Write the loop yourself vs `create_agent`

[loop_demo.py](../loop_demo.py) does the same task both ways.

| | WAY 1: your own loop | WAY 2: `create_agent` |
|---|---|---|
| Tell the model the tools | `model.bind_tools(tools)` | Done for you |
| Call the model | `model_with_tools.invoke(messages)` | Done for you |
| Check for tool calls | `if not reply.tool_calls: break` | Done for you |
| Run the tool | `tools_by_name[call["name"]].invoke(call["args"])` | Done for you |
| Send the result back | `ToolMessage(str(result), tool_call_id=call["id"])` | Done for you |
| Lines of code | About 12 | 2 |

`bind_tools` only tells the model which tools exist. It does not run them.

### Errors inside the flow

The tool returns `"Error: Cannot divide by zero"` as a normal result.
The model reads it as an observation and explains the problem to the user. The program does not crash.

---

## Self-check questions

1. **Name the four LangChain core abstractions.**
   Chat models, prompts, tools and agents.

2. **What does `@tool` take from a Python function?**
   The name (tool name), the docstring (description) and the type hints (argument schema).

3. **What is the difference between `PromptTemplate` and `ChatPromptTemplate`?**
   `PromptTemplate` returns one string. `ChatPromptTemplate` returns a list of messages with roles (system, human, ai).

4. **What does `prompt | model | StrOutputParser()` do?**
   It is an LCEL chain. The prompt fills the blanks, the model replies, and the parser returns only the text.

5. **A chain or an agent: which one decides its own steps?**
   The agent. A chain always runs the same fixed steps.

6. **How does a LangChain agent know that it is finished?**
   The model returns an `AIMessage` with no `tool_calls`. That message is the final answer.

7. **Which message holds a tool result, and how is it linked to its request?**
   `ToolMessage`. Its `tool_call_id` equals the `id` of the tool call in the `AIMessage`.

8. **Does `bind_tools` run the tools?**
   No. It only sends the tool schemas to the model. Your loop or `create_agent` runs them.

9. **How does a LangChain model "remember" an earlier message?**
   It does not. You send the old messages again, for example with a `placeholder` slot and `InMemoryChatMessageHistory`.

10. **What does `create_agent` return, and what do you pass to `invoke`?**
    A LangGraph graph. You pass `{"messages": [("user", "question")]}`. The answer is `result["messages"][-1]`.

11. **What is middleware in `create_agent`?**
    A hook that runs around model calls or tool calls. Example: `@wrap_tool_call` changes an empty tool result.
