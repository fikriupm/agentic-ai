# 4. OpenAI Responses API and Agents SDK (15% of the exam)

Concepts evaluated:

1. Explain how the OpenAI Responses API supports agentic applications.
2. Explain how the core primitives of the OpenAI Agents SDK: Agent, Runner, Tool, Handoffs, and Guardrails support building agentic workflows.
3. Apply function calling and tools to extend agent capabilities using the OpenAI Agents SDK.
4. Explain multi-agent design patterns and how handoffs route work between specialized agents.
5. Explain how guardrails in the OpenAI Agents SDK validate inputs, outputs, and agent actions to control agent behavior.

Source: the official exam guide "1Z0-1157-26: Agentic AI Foundations Associate".

Versions in this project's `.venv`: openai 3.8.0, openai-agents 0.26.2.
The lesson files run on Ollama (`qwen3:8b`), because Ollama speaks the same Responses API. The video uses OpenAI models.

---

## 4.1 How the Responses API supports agentic applications

### What it is

The Responses API is OpenAI's main API for model calls: `client.responses.create(...)`.
It replaces Chat Completions for new work and was made for agents: tools, state and many steps.

```python
from openai import OpenAI

client = OpenAI()   # reads OPENAI_API_KEY from the environment
response = client.responses.create(
    model="gpt-5.5",
    instructions="You are a helpful teacher who explains things simply.",   # system prompt
    input="What is the difference between an agent and a chatbot?",        # a string or a list of items
)
print(response.output_text)   # shortcut: all text parts joined
```

See [OpenAI/01_hello_responses.py](../OpenAI/01_hello_responses.py).

### Chat Completions vs Responses API

| | Chat Completions | Responses API |
|---|---|---|
| Call | `client.chat.completions.create(messages=[...])` | `client.responses.create(input=...)` |
| Input | A list of messages (always) | A string, or a list of items |
| System prompt | A `{"role": "system"}` message | The `instructions` parameter |
| Output | `choices[0].message` | `output`: a list of typed items (`message`, `function_call`, `reasoning`, ...). `output_text` for the text. |
| Conversation state | Stateless. You send the full history each time. | Can be stateful. Send `previous_response_id` and the server remembers the history. |
| Built-in (hosted) tools | No | Yes: web search, file search, code interpreter, computer use, remote MCP |
| Several steps in one call | No | Yes, with hosted tools (the server runs them) |

### The five features that make it agentic

| Feature | What it gives the agent | Where you see it |
|---|---|---|
| **Typed output items** | Code can see if the model wants a tool (`function_call`) or is done (`message`) | `item.type == "function_call"` in [OCI/oci_first_agent.py:193-194](../OCI/oci_first_agent.py#L193-L194) |
| **Function calling** | The model asks for your functions, with JSON arguments | `tools=MATH_TOOLS` |
| **Server-side state** | No need to resend the history | `previous_response_id=response.id` in [OCI/oci_first_agent.py:218-223](../OCI/oci_first_agent.py#L218-L223) |
| **Hosted tools** | The server runs search, file search and code for you | `WebSearchTool()` in the Agents SDK |
| **Reasoning items** | Reasoning models keep their reasoning between steps | `reasoning` items in `output` |

### The agent loop with the plain Responses API

This is the loop that you write by hand. The Agents SDK writes it for you (4.2).

1. Call `responses.create` with the question and `tools`.
2. Look for `function_call` items in `response.output`.
3. If there are none, `response.output_text` is the final answer. Stop.
4. Run each function. Make a `function_call_output` item with the same `call_id`.
5. Call `responses.create` again with `previous_response_id` and the outputs. Go to step 2.

| Item | Who makes it | Key fields |
|---|---|---|
| `function_call` | The model | `name`, `arguments` (a JSON string), `call_id` |
| `function_call_output` | Your code | `call_id` (the same), `output` (a string) |

Stateless servers: Ollama ignores `previous_response_id`. So [OCI/oci_first_agent_ollama.py:51-61](../OCI/oci_first_agent_ollama.py#L51-L61) keeps the history list itself and sends all of it each round.

Why this matters for Oracle: OCI Generative AI has an OpenAI-compatible Responses API. The same OpenAI client works with a different `base_url` (Topic 5).

---

## 4.2 The core primitives of the Agents SDK

The Agents SDK (`pip install openai-agents`, `import agents`) is a small framework on top of the Responses API.

| Primitive | What it is | Role in the workflow | Code |
|---|---|---|---|
| **Agent** | An LLM with a name, instructions, tools, handoffs and guardrails | Defines **who** does the work and **how** | `Agent(name=..., instructions=..., tools=[...])` |
| **Runner** | The loop | **Runs** the agent: calls the model, runs tools, follows handoffs, stops | `Runner.run_sync(agent, "question")` |
| **Tool** | A function or service the agent can call | Lets the agent **act** and get data | `@function_tool`, `WebSearchTool()` |
| **Handoff** | A transfer of the conversation to another agent | **Routes** work to a specialist | `Agent(..., handoffs=[math_agent, history_agent])` |
| **Guardrail** | A check that runs beside the agent | **Validates** input, output or tool calls, and can stop the run | `@input_guardrail`, `@output_guardrail`, `@tool_input_guardrail` |

Other parts you may see: **Sessions** (memory between runs, for example `SQLiteSession`), **Tracing** (a record of every step, shown in the OpenAI dashboard), **Context** (your own data passed to tools and guardrails).

### Agent

```python
from agents import Agent, Runner

agent = Agent(
    name="History Tutor",
    instructions="You are a friendly history tutor. Always include a fun fact.",
    model="gpt-5.5",
)
result = Runner.run_sync(agent, "Who was the first president of the United States?")
print(result.final_output)
```

See [OpenAI/04_first_agent.py](../OpenAI/04_first_agent.py).

| `Agent` field | What it does |
|---|---|
| `name` | A label. Used in tracing and in handoff tool names. |
| `instructions` | The system prompt |
| `model` | The model name, or a model object (the lessons use `OpenAIResponsesModel` with Ollama) |
| `tools` | Function tools and hosted tools |
| `handoffs` | Agents this agent may hand the conversation to |
| `handoff_description` | Tells **other** agents when to hand off to this one |
| `input_guardrails`, `output_guardrails` | Checks on the input and on the final output |
| `output_type` | A Pydantic class. The final output must match it (structured output). |
| `mcp_servers` | MCP servers whose tools this agent can use (Topic 3) |
| `model_settings` | Temperature and other model settings |
| `tool_use_behavior` | `"run_llm_again"` (default: the model reads the tool result) or `"stop_on_first_tool"` (the tool result is the final output) |

### Runner

| Method | Use |
|---|---|
| `Runner.run_sync(agent, input)` | Normal Python script. It waits for the answer. |
| `await Runner.run(agent, input)` | Inside `async` code (for example a web server, or several runs at once) |
| `Runner.run_streamed(agent, input)` | Shows events and text while they are made |

What the Runner loop does on each turn:

```
            +---------------------------+
            | call the current agent's  |
            | model with the history    |
            +-------------+-------------+
                          |
     +--------------------+---------------------+
     |                    |                     |
 final output        tool calls              handoff
 (no tool calls,     run the tools,          switch the current agent,
 matches output_type) add results,           keep the history,
     |                loop again             loop again
     v
   stop: result.final_output
```

- The loop stops when the agent gives a final output.
- `max_turns` limits the turns. The default is 10. Over the limit, the SDK raises `MaxTurnsExceeded`.
- A guardrail tripwire stops the run with an exception (4.5).

What the result holds:

| Field | Holds |
|---|---|
| `result.final_output` | The final answer (text, or an `output_type` object) |
| `result.last_agent` | The agent that gave the final answer (useful after handoffs) |
| `result.new_items` | Each step: messages, tool calls, tool outputs, handoffs |
| `result.final_output_as(Type)` | The final output, cast to a type |

---

## 4.3 Function calling and tools

### Function tools

```python
from agents import Agent, function_tool

@function_tool
def lookup_order(order_id: str) -> str:
    """Look up the status of a customer order by order ID (e.g., ORD-001)."""
    order = ORDERS_DB.get(order_id.upper())
    if order:
        return f"Order {order_id.upper()}: {order['status']}"
    return f"Order {order_id} not found. Please check the order ID and try again."

order_agent = Agent(name="Order_Status_Agent", instructions="...", tools=[lookup_order])
```

Source: [OpenAI/08_customer_support.py:56-67](../OpenAI/08_customer_support.py#L56-L67).

`@function_tool` works like LangChain `@tool`:

| From the function | Becomes |
|---|---|
| Function name | Tool name |
| Docstring | Tool description (also the argument descriptions, if the docstring has them) |
| Type hints | JSON schema for the arguments (strict mode by default) |

Useful `@function_tool` options (checked in 0.26.2): `name_override`, `description_override`, `failure_error_function`, `needs_approval`, `timeout`, `tool_input_guardrails`, `tool_output_guardrails`.

### When a tool fails

| Tool code | What the model sees |
|---|---|
| Returns an error string, for example `"Order not found..."` | That exact text. The model can explain it or ask again. |
| Raises an exception, for example `raise ValueError("Division by zero")` in [05_function_tools.py:42-47](../OpenAI/05_function_tools.py#L42-L47) | By default: `"An error occurred while running the tool."` The SDK hides the real exception from the model. Use `failure_error_function` to send a safe, specific message. |

Good practice: return a clear message for errors you expect. It helps the model, and it shows no internal details (OWASP A10:2025, Mishandling of Exceptional Conditions).

### Types of tools

| Tool type | Runs where | Examples |
|---|---|---|
| **Function tools** | In your Python process | `@function_tool def lookup_order(...)` |
| **Hosted tools** | On OpenAI's servers | `WebSearchTool`, `FileSearchTool` (search your vector stores), `CodeInterpreterTool`, `HostedMCPTool` |
| **Agents as tools** | Another agent, called like a function | `translator.as_tool(tool_name=..., tool_description=...)` |
| **MCP tools** | An MCP server (Topic 3) | `Agent(mcp_servers=[MCPServerStdio(...)])`. Also `MCPServerStreamableHttp`, `MCPServerSse`. |

Hosted tools need OpenAI's servers. So [08_customer_support.py:157-158](../OpenAI/08_customer_support.py#L157-L158) comments out `WebSearchTool()` on Ollama.

### Function calling in one picture

```
 Agent(tools=[lookup_order])
   |  the SDK sends the tool schema to the model
   v
 model: function_call lookup_order({"order_id": "ORD-001"})
   |  the Runner runs the Python function
   v
 function_call_output: "Order ORD-001: Shipped"
   |  the Runner sends it back (tool_use_behavior="run_llm_again")
   v
 model: "Your order ORD-001 has shipped and arrives March 22."
```

---

## 4.4 Multi-agent design patterns and handoffs

### Why use more than one agent

One agent with many tools and long instructions gets confused. It picks wrong tools.
Small specialist agents each have short instructions and few tools. Each one does its job better.

### The patterns

| Pattern | How it works | Who gives the final answer | SDK feature |
|---|---|---|---|
| **Handoff (triage / routing)** | A triage agent reads the request and **transfers** the conversation to one specialist | The specialist | `handoffs=[...]` |
| **Manager (agents as tools)** | A manager agent **calls** specialists as tools and keeps control | The manager | `agent.as_tool(...)` |
| **Code orchestration (chaining)** | Your Python code runs agents in a fixed order, or in parallel | Your code decides | `Runner.run` calls, `asyncio.gather` |
| **Guardrail agent** | A small agent checks input or output for another agent | Not an answer; it allows or blocks | `@input_guardrail` that runs a checker agent |

### Handoff vs agent as tool

| | Handoff | Agent as tool |
|---|---|---|
| Control | Moves to the specialist. The triage agent is finished. | Stays with the manager |
| History | The specialist gets the conversation history | The sub-agent gets only the input the manager gives it |
| The user talks to | The specialist | The manager |
| Use when | One specialist should own the rest of the conversation | One agent must combine the results of several specialists |

### How a handoff works

1. The SDK shows each handoff to the model as a tool. Its name is `transfer_to_<agent_name>`. Example: `transfer_to_math_tutor`.
2. The tool description comes from the specialist's `handoff_description`.
3. The model of the triage agent "calls" that tool.
4. The Runner switches the current agent to the specialist. It keeps the conversation history.
5. The specialist answers, and can use its own tools. `result.last_agent` shows who answered.

```python
math_agent = Agent(
    name="Math Tutor",
    handoff_description="Specialist for math questions, calculations, and equations.",
    instructions="Explain math step by step with worked examples.",
)
history_agent = Agent(
    name="History Tutor",
    handoff_description="Specialist for history questions and historical events.",
    instructions="Answer history questions with key facts and context.",
)
triage_agent = Agent(
    name="Triage Agent",
    instructions="Route each question to the right specialist tutor.",
    handoffs=[math_agent, history_agent],
)
result = Runner.run_sync(triage_agent, "What is 15% of 240?")
print(result.last_agent.name)   # Math Tutor
```

See [OpenAI/06_multi_agent_handoffs.py](../OpenAI/06_multi_agent_handoffs.py).
The question "How does photosynthesis work?" has no science tutor. The triage agent answers it itself, as its instructions say.

`handoff()` options, for more control (checked in 0.26.2):

| Option | Use |
|---|---|
| `on_handoff` | Run your code when the handoff happens (for example, load customer data) |
| `input_type` | The model must send data with the handoff (for example a reason) |
| `input_filter` | Change the history that the next agent sees (for example, remove tool calls) |
| `tool_name_override`, `tool_description_override` | Change the handoff tool name or description |

### The full system: customer support

[OpenAI/08_customer_support.py](../OpenAI/08_customer_support.py) uses every primitive:

```
 Customer ──> input guardrail (support_only) ──blocked──> "Blocked: not a support question"
                 |
                 v allowed
          Customer_Support_Triage
            |            |              |
     handoff|     handoff|       handoff|
            v            v              v
  Order_Status_Agent  Refund_Agent    FAQ_Agent
  tool: lookup_order  tool: process_refund   (WebSearchTool in the video)
```

Lesson from this file: the `handoff_description` decides the routing. qwen3:8b sent "return policy" to the refund agent, so the description was changed to "for a specific order" ([08_customer_support.py:138-140](../OpenAI/08_customer_support.py#L138-L140)).

---

## 4.5 Guardrails: validate inputs, outputs and agent actions

### Three kinds of guardrails

| Guardrail | Checks | Runs | Attach with | When the tripwire fires |
|---|---|---|---|---|
| **Input guardrail** | The user's input | On the **first** agent of the run, before or beside its first model call | `Agent(input_guardrails=[...])`, `@input_guardrail` | Raises `InputGuardrailTripwireTriggered` |
| **Output guardrail** | The final output | On the **final** agent, after it answers | `Agent(output_guardrails=[...])`, `@output_guardrail` | Raises `OutputGuardrailTripwireTriggered` |
| **Tool guardrail** (agent actions) | A tool call's arguments, or a tool's result | Before or after a function tool runs | `@function_tool(tool_input_guardrails=[...], tool_output_guardrails=[...])` | `allow()`, `reject_content(...)` (the model gets a message instead), or `raise_exception()` |

Notes:

- By default, a handoff skips the input guardrails of the next agent. `RunConfig.run_handoff_input_guardrails` turns them on.
- `needs_approval` on a function tool asks a human before the tool runs. Use it for risky actions such as refunds.

### How an input guardrail works

```python
from pydantic import BaseModel
from agents import Agent, Runner, GuardrailFunctionOutput, input_guardrail, InputGuardrailTripwireTriggered

class TopicCheck(BaseModel):          # structured output for the checker
    is_on_topic: bool

checker = Agent(name="Topic Checker",
                instructions="Return is_on_topic=True ONLY for history questions.",
                output_type=TopicCheck)

@input_guardrail                       # default: run_in_parallel=True
async def history_only(ctx, agent, input):
    r = await Runner.run(checker, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=r.final_output,                     # extra info, for logs
        tripwire_triggered=not r.final_output.is_on_topic,
    )

history_agent = Agent(name="History Tutor", instructions="...", input_guardrails=[history_only])

try:
    Runner.run_sync(history_agent, "Write me a Python function to sort a list.")
except InputGuardrailTripwireTriggered:
    print("Blocked by guardrail: I only answer history questions.")
```

See [OpenAI/07_guardrails.py](../OpenAI/07_guardrails.py).

| Part | Job |
|---|---|
| Checker agent | A small, cheap agent that decides yes or no |
| `output_type=TopicCheck` | Forces a clear `True` / `False`, not free text |
| `GuardrailFunctionOutput` | The guardrail's result: `tripwire_triggered` and `output_info` |
| Tripwire | If `True`, the SDK stops the run and raises an exception |
| `try / except` | Your code catches the exception and shows a safe message |

Catch only the tripwire exception. [08_customer_support.py:198-200](../OpenAI/08_customer_support.py#L198-L200) does this. If you catch every exception, a model error also prints "Blocked".

### `run_in_parallel`

| Setting | What happens | Good for |
|---|---|---|
| `True` (default) | The guardrail and the agent start at the same time. A tripwire cancels the agent. | Speed (lower latency) |
| `False`: `@input_guardrail(run_in_parallel=False)` | The guardrail runs first. The agent starts only if the input passes. | Cost and safety: a blocked input uses no main-model tokens and calls no tools |

### Output guardrail (not in the lesson files)

```python
from agents import output_guardrail

@output_guardrail
async def no_card_numbers(ctx, agent, output):
    return GuardrailFunctionOutput(output_info=None,
                                   tripwire_triggered="card number" in str(output).lower())

agent = Agent(name="Support", instructions="...", output_guardrails=[no_card_numbers])
```

Use output guardrails to stop leaks of personal data, unsafe content or a wrong format.

---

## Self-check questions

1. **Name three ways the Responses API supports agents better than Chat Completions.**
   Typed output items (for example `function_call`), server-side state with `previous_response_id`, and hosted tools such as web search.

2. **What does `previous_response_id` do?**
   The server remembers the earlier conversation, so you send only the new items.

3. **Name the five core primitives of the Agents SDK.**
   Agent, Runner, Tool, Handoffs and Guardrails.

4. **What is the job of the Runner?**
   It runs the loop: it calls the model, runs tools, follows handoffs and stops at the final output.

5. **What is the default `max_turns`, and what happens when it is passed?**
   10. The SDK raises `MaxTurnsExceeded`.

6. **What does `@function_tool` use to build the tool schema?**
   The function name, the docstring and the type hints.

7. **A function tool raises an exception. What does the model see by default?**
   A general message: "An error occurred while running the tool." Use `failure_error_function` for a specific, safe message.

8. **What is the difference between a function tool and a hosted tool?**
   A function tool runs in your code. A hosted tool, such as `WebSearchTool`, runs on OpenAI's servers.

9. **What is the difference between a handoff and an agent used as a tool?**
   A handoff moves control and the history to the specialist, which answers the user. An agent as a tool returns its result to the manager, which keeps control.

10. **How does the triage agent know which specialist to choose?**
    From each specialist's `handoff_description`. The SDK shows it as the description of a `transfer_to_<name>` tool.

11. **How do you find which agent gave the final answer?**
    `result.last_agent.name`.

12. **Which guardrail runs on which agent?**
    Input guardrails: the first agent. Output guardrails: the final agent. Tool guardrails: each function tool call that has them.

13. **What is a tripwire?**
    `tripwire_triggered=True` in `GuardrailFunctionOutput`. The SDK stops the run and raises an exception, for example `InputGuardrailTripwireTriggered`.

14. **Why use `run_in_parallel=False`?**
    The blocked input never reaches the main agent, so no tokens are used and no tools run. The trade-off is more latency.

15. **How do guardrails control agent actions, not only text?**
    Tool input and output guardrails check each tool call, and `needs_approval` asks a human before a risky tool runs.
