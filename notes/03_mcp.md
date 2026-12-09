# 3. Model Context Protocol (MCP) Fundamentals (15% of the exam)

Concepts evaluated:

1. Explain the role of the MCP in standardizing integration between AI agents and external tools.
2. Explain MCP core components: hosts, clients, servers, tools, resources, and prompts and the role each plays in agent-tool integration.
3. Describe the MCP message format (JSON-RPC 2.0) and transport options (stdio and Streamable HTTP).
4. Integrate MCP capabilities into an Agentic AI workflow.

Source: the official exam guide "1Z0-1157-26: Agentic AI Foundations Associate".

Versions in this project's `.venv`: mcp 1.30.0 (protocol version `2025-11-25`), langchain-mcp-adapters 0.3.2.

---

## 3.1 The role of MCP: one standard to connect agents and tools

### The problem MCP solves

Without MCP, each AI app writes its own code for each tool or data source.

| | Without MCP | With MCP |
|---|---|---|
| 3 AI apps × 4 tools | 3 × 4 = **12** custom integrations | 3 clients + 4 servers = **7** |
| Rule | N apps × M tools (N×M) | N + M |
| Add a new tool | Change every app | Write one server. All apps can use it. |
| Tool lives in | The agent's own code (`@tool`) | A separate server process |
| Tools are found | Hard-coded in a list | Discovered at run time (`tools/list`) |

MCP is an open protocol. Anthropic published it in November 2024. Many AI apps use it now.
A common comparison: MCP is like USB-C for AI apps. One plug type fits many devices.

### What "standardizing" means

MCP fixes 4 things for all apps and all tools:

1. **How to connect**: the transport (stdio or Streamable HTTP).
2. **How to talk**: the message format (JSON-RPC 2.0).
3. **How to find out what a server can do**: discovery (`tools/list`, `resources/list`, `prompts/list`).
4. **How to use it**: fixed methods (`tools/call`, `resources/read`, `prompts/get`).

### MCP vs function calling vs a normal API

| | Function calling | MCP | A normal REST API |
|---|---|---|---|
| Question it answers | How does the **model** ask for a tool? | How does the **app** find and call tools that live outside it? | How do I call this one service? |
| Between | Model ↔ app | App (client) ↔ tool server | App ↔ one service |
| Standard for all tools? | No. Each provider has its own format. | Yes | No. Each API is different. |

Exam point: MCP does not replace function calling. They work together.
The model uses function calling to ask for a tool. The app uses MCP to run that tool on a server.

### Before and after, in this project

| Before: [first_agent.py](../first_agent.py) | After: [mcp_math/](../mcp_math/) |
|---|---|
| Tools written with `@tool` inside the agent file | Tools written with `@mcp.tool()` in [mcp_server.py](../mcp_math/mcp_server.py) |
| Only this agent can use them | Any MCP client can use them: your agent, Claude Desktop, Cursor, VS Code |
| `tools = [add, multiply, divide, square_root]` | `tools = await client.get_tools()` (discovered) |
| `create_agent(model, tools)` | `create_agent(model, tools)` (the same) |

The agent code does not change. Only the place where the tools live changes.

---

## 3.2 MCP core components

### Hosts, clients and servers

```
 +------------------------- HOST (the AI app) --------------------------+
 |                                                                      |
 |   LLM  <-->  agent loop                                              |
 |                 |                                                    |
 |        +--------+---------+                                          |
 |        |                  |                                          |
 |   +----------+       +----------+                                    |
 |   | CLIENT 1 |       | CLIENT 2 |      one client for each server    |
 |   +----------+       +----------+                                    |
 +--------|------------------|------------------------------------------+
          | stdio            | stdio or HTTP
     +----------+       +------------------------+
     | SERVER 1 |       | SERVER 2               |---> OCI Usage API
     | Math     |       | oracle.oci-usage-mcp-  |
     +----------+       | server                 |
                        +------------------------+
```

| Component | What it is | Job | In this project |
|---|---|---|---|
| **Host** | The AI application that the user works with. It holds the LLM. | Starts the clients. Decides what goes to the model. Asks the user for approval. | The agent program, for example [mcp_agent.py](../mcp_math/mcp_agent.py). Also Claude Desktop, Cursor, VS Code. |
| **Client** | A connector inside the host | Keeps **one** connection to **one** server. Sends requests, gets responses. | `MultiServerMCPClient` (one client for each server entry), or `ClientSession` |
| **Server** | A program that offers capabilities | Exposes tools, resources and prompts. Does the real work. | [mcp_server.py](../mcp_math/mcp_server.py) (we wrote it), `oracle.oci-usage-mcp-server` (Oracle wrote it) |

Rules to remember:

- One host can have many clients.
- Each client connects to exactly one server (1:1).
- A server does not know which model the host uses. It only answers MCP messages.
- A server can be local (a subprocess) or remote (a web service).

### The three server primitives: tools, resources, prompts

| Primitive | What it is | Who controls it | List / use methods | Example |
|---|---|---|---|---|
| **Tools** | Functions that **do** something. They can change things. | The **model** decides when to call them | `tools/list`, `tools/call` | `multiply(a, b)`, "get OCI cost", "create a ticket" |
| **Resources** | Read-only **data**, found by a URI | The **application** (host) decides what to attach | `resources/list`, `resources/read` | A file, a table schema, `config://app` |
| **Prompts** | Reusable prompt **templates** with arguments | The **user** picks them (for example a slash command) | `prompts/list`, `prompts/get` | "Review this code", "Summarize this cost report" |

Memory aid: **tools = verbs (act), resources = nouns (read), prompts = templates (ask)**.

### The role of each component in agent-tool integration

| Component | Role in one sentence |
|---|---|
| Host | Runs the agent and the LLM, and decides what the model sees. |
| Client | Connects the host to one server and speaks MCP for it. |
| Server | Wraps an outside system (an API, a database, files) behind MCP. |
| Tools | Let the agent act on the outside system. |
| Resources | Give the agent read-only context from the outside system. |
| Prompts | Give the user ready-made, tested ways to ask for a task. |

How a FastMCP server declares each one (the decorators exist in mcp 1.30.0):

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool()                               # Tool: the model can call it
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b

@mcp.resource("config://units")           # Resource: data with a URI
def units() -> str:
    return "All numbers are in USD."

@mcp.prompt()                             # Prompt: a template the user can pick
def explain_cost(service: str) -> str:
    return f"Explain why the {service} cost went up this month."
```

Only `@mcp.tool()` is in [mcp_server.py](../mcp_math/mcp_server.py). The resource and prompt above are examples for the exam.

As with LangChain `@tool`, FastMCP takes the name from the function, the description from the docstring and the schema from the type hints.

### Client features (not in the exam list, but you may see them)

| Feature | What the server can ask the client |
|---|---|
| Sampling | "Ask your LLM this for me." The server uses the host's model. |
| Roots | "Which folders or URIs may I work in?" |
| Elicitation | "Ask the user for this extra information." |

---

## 3.3 Message format and transport options

### Message format: JSON-RPC 2.0

All MCP messages are JSON-RPC 2.0. Each message has `"jsonrpc": "2.0"`.

| Message type | Has `id`? | Has | Reply expected? |
|---|---|---|---|
| **Request** | Yes | `method`, `params` | Yes |
| **Response** | Yes (the same `id` as the request) | `result` **or** `error` | No |
| **Notification** | No | `method`, `params` | No |

The `id` links a response to its request. A notification has no `id`, so nobody replies.

### A real exchange with `mcp_math/mcp_server.py`

These messages were captured from your math server over stdio (`>>` = client sends, `<<` = server replies). Long lines are shortened.

**1. Initialize (handshake)**

```json
>> {"jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-11-25", "capabilities": {},
               "clientInfo": {"name": "demo", "version": "1.0"}}}

<< {"jsonrpc": "2.0", "id": 1, "result": {
     "protocolVersion": "2025-11-25",
     "capabilities": {"prompts": {...}, "resources": {...}, "tools": {...}},
     "serverInfo": {"name": "Math", "version": "1.30.0"}}}

>> {"jsonrpc": "2.0", "method": "notifications/initialized"}
```

**2. Discover the tools**

```json
>> {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}

<< {"jsonrpc": "2.0", "id": 2, "result": {"tools": [
     {"name": "add",
      "description": "Add two numbers together. Use for addition operations.",
      "inputSchema": {"type": "object",
                      "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                      "required": ["a", "b"]}},
     ...]}}
```

**3. Call a tool**

```json
>> {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
    "params": {"name": "multiply", "arguments": {"a": 15, "b": 8}}}

<< {"jsonrpc": "2.0", "id": 3, "result": {
     "content": [{"type": "text", "text": "120.0"}],
     "structuredContent": {"result": 120.0},
     "isError": false}}
```

**4. A tool error**

```json
>> {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
    "params": {"name": "nope", "arguments": {}}}

<< {"jsonrpc": "2.0", "id": 4, "result": {
     "content": [{"type": "text", "text": "Unknown tool: nope"}],
     "isError": true}}
```

### Parts of a tool result

| Field | Holds | Read by |
|---|---|---|
| `content` | A list of parts (`text`, `image` and others) | The model (as the observation) |
| `structuredContent` | The result as typed JSON | Your code (for example to save a CSV) |
| `isError` | `true` if the tool failed | The model sees the error text and can try again |

Two kinds of errors:

| Error kind | How it comes back | Example |
|---|---|---|
| Tool error | A normal `result` with `"isError": true` | Unknown tool, divide by zero, the API failed |
| Protocol error | A JSON-RPC `error` object with a `code` and a `message` | Unknown method (standard JSON-RPC code `-32601`), bad JSON |

### The lifecycle of a connection

| Phase | Messages | What happens |
|---|---|---|
| 1. Initialize | `initialize` request → response, then `notifications/initialized` | Client and server agree on the protocol version and the capabilities |
| 2. Operate | `tools/list`, `tools/call`, `resources/read`, `prompts/get`, ... | Normal work |
| 3. Shut down | Close the transport (stdio: close the streams, stop the process) | The connection ends |

In code, `await session.initialize()` does phase 1 for you.

### Main methods

| Method | Type | Use |
|---|---|---|
| `initialize` | Request | Start the session and agree on capabilities |
| `notifications/initialized` | Notification | The client says "I am ready" |
| `tools/list` | Request | Get all tools with their input schemas |
| `tools/call` | Request | Run one tool with arguments |
| `resources/list`, `resources/read` | Request | List data, read one item by URI |
| `prompts/list`, `prompts/get` | Request | List templates, get one filled template |
| `notifications/tools/list_changed` | Notification | The server says "my tool list changed" |

### Transport options

The transport is how the JSON-RPC messages travel. The message format is the same for each transport.

| | **stdio** | **Streamable HTTP** |
|---|---|---|
| Where the server runs | On the same machine, as a subprocess | Anywhere: a web service, local or remote |
| Who starts the server | The client starts it (`command` + `args`) | The server runs on its own. The client connects to a URL. |
| How messages travel | stdin (client → server) and stdout (server → client), one JSON message per line | HTTP POST for each message. The server can stream replies with SSE (Server-Sent Events). |
| Number of clients | One | Many |
| Authentication | Not needed (local process). The server uses local credentials, for example `~/.oci/config`. | Needed. Use HTTP auth, for example OAuth or a bearer token. |
| Use for | Local tools, development, desktop apps | Shared tools, cloud services, many users |
| In this project | All examples: `"transport": "stdio"` | The commented `"weather"` server in [mcp_agent.py:104-107](../mcp_math/mcp_agent.py#L104-L107) |

Old transport: **HTTP + SSE** (two endpoints) was the remote transport in the first spec (2024-11-05). Streamable HTTP replaced it in the spec of 2025-03-26. Libraries still accept `"sse"` for old servers.

Transport names in code:

| Library | Names it accepts |
|---|---|
| FastMCP `mcp.run(transport=...)` | `"stdio"`, `"sse"`, `"streamable-http"` |
| `MultiServerMCPClient` | `"stdio"`, `"sse"`, `"streamable_http"` (also `"streamable-http"` or `"http"`), `"websocket"` |

WebSocket is in the LangChain adapter, but it is not one of the standard MCP transports.

### The stdio rule: never print to stdout

With stdio, stdout carries the MCP messages. A normal `print()` puts extra text there and breaks the connection.
Write logs to stderr: `print("...", file=sys.stderr)`. See [mcp_server.py:35-36](../mcp_math/mcp_server.py#L35-L36).

---

## 3.4 Integrate MCP into an agentic AI workflow

### The full flow

```
 user ──> agent (host) ──> model: "use multiply(15, 8)"      (function calling)
                │
                └─> MCP client ──tools/call──> MCP server ──> runs multiply   (MCP)
                                <── result 120.0 ──┘
                │
 model reads ToolMessage "120.0" ──> asks for the next tool, or gives the final answer
```

Step by step:

| # | Step | Code |
|---|---|---|
| 1 | Describe how to reach each server | `MultiServerMCPClient({...})` or `StdioServerParameters(...)` |
| 2 | Connect and do the handshake | Automatic, or `await session.initialize()` |
| 3 | Discover the tools (`tools/list`) | `await client.get_tools()` or `await load_mcp_tools(session)` |
| 4 | The adapter turns each MCP tool into a LangChain tool | Automatic |
| 5 | Build the agent as before | `create_agent(model, tools=tools, ...)` |
| 6 | Run it async | `await agent.ainvoke({"messages": [...]})` |
| 7 | When the model asks for a tool, the adapter sends `tools/call` to the server | Automatic |

MCP connections are async (they start processes or use the network). So use `async def`, `await` and `ainvoke`, not `invoke`.

### Three ways to use an MCP server in this project

| File | How | When to use |
|---|---|---|
| [01_oci_usage_mcp_client.py](../mcp_tutorial/01_oci_usage_mcp_client.py) | `stdio_client` + `ClientSession` + `session.list_tools()`. No model, no agent. | To see what a server offers |
| [02_oci_usage_mcp_agent.py](../mcp_tutorial/02_oci_usage_mcp_agent.py) | `ClientSession` + `load_mcp_tools(session)` + `create_agent` | One server, and one session for all tool calls |
| [mcp_agent.py](../mcp_math/mcp_agent.py), [03_multi_server_agent.py](../mcp_tutorial/03_multi_server_agent.py) | `MultiServerMCPClient` + `get_tools()` + `create_agent` | One or many servers, with the least code |

Note: `MultiServerMCPClient.get_tools()` opens a new session for each tool call by default. With `ClientSession` you keep one session open.

### One agent, many servers

[03_multi_server_agent.py:39-55](../mcp_tutorial/03_multi_server_agent.py#L39-L55) connects to 2 servers in one client:

```python
client = MultiServerMCPClient({
    "oci_usage": {"command": "uvx", "args": ["oracle.oci-usage-mcp-server"],
                  "transport": "stdio", "env": {**os.environ, "OCI_CONFIG_PROFILE": "DEFAULT"}},
    "math":      {"command": sys.executable, "args": [str(math_server_path)],
                  "transport": "stdio"},
})
tools = await client.get_tools()   # one list with the tools of both servers
```

- The agent does not know which server a tool comes from.
- "What is 15 multiplied by 8?" → the model picks `multiply` from the math server.
- "What was my OCI cost?" → the model picks the tool from Oracle's server.
- To add a server, add one entry. The agent code does not change.

### Read a tool result in LangChain

| Field of the `ToolMessage` | Holds | Use |
|---|---|---|
| `msg.content` | The MCP `content` (text for the model) | Show it, or let the model read it |
| `msg.artifact["structured_content"]["result"]` | The MCP `structuredContent` as Python data | Your code uses the real data, for example a CSV. See [02_oci_usage_mcp_agent.py:151-152](../mcp_tutorial/02_oci_usage_mcp_agent.py#L151-L152). |

Why this matters: the CSV rows come from the tool, not from the model. The model cannot change the numbers.

### Other MCP hosts

- Desktop and IDE apps: Claude Desktop, Cursor, VS Code.
- The OpenAI Agents SDK (Topic 4) has `MCPServerStdio`, `MCPServerStreamableHttp` and `MCPServerSse` (checked in this `.venv`).
- Oracle ships MCP servers, for example `oracle.oci-usage-mcp-server`. Topic 6 covers the Autonomous AI Database MCP Server.

### Safety with MCP

| Risk | What can happen | What to do |
|---|---|---|
| Secrets in code (OWASP A07:2025, Authentication Failures) | A token in a server config gets into git | Read tokens from the environment, for example `"env": {"GITHUB_TOKEN": os.getenv("GITHUB_TOKEN")}` |
| An untrusted server (OWASP A03:2025, Software Supply Chain Failures) | The server code runs on your machine with your credentials | Use only servers from sources you trust. Pin the version. |
| Tool poisoning / indirect prompt injection | A tool description or a tool result holds hidden instructions | Treat tool results as data. Use output guardrails (Topic 1.4). |
| Too much permission | The server can delete or change data | Give the server's credentials the least privilege. Ask the user before risky tool calls. |
| The model invents data | An empty result makes a small model guess | System prompt: "Do not invent numbers." Middleware that explains empty results. |

---

## Self-check questions

1. **What problem does MCP solve?**
   The N×M problem. Without MCP each app needs custom code for each tool. With MCP, N apps and M tools need only N + M parts.

2. **Does MCP replace function calling?**
   No. The model uses function calling to ask for a tool. MCP is how the app finds and runs the tool on a server.

3. **What are the host, the client and the server?**
   Host: the AI app with the LLM. Client: a connector in the host, one for each server. Server: the program that offers tools, resources and prompts.

4. **How many servers can one client connect to?**
   One. The relation is 1:1. A host uses many clients to reach many servers.

5. **Tools, resources and prompts: who controls each one?**
   Tools: the model. Resources: the application. Prompts: the user.

6. **Which message format does MCP use?**
   JSON-RPC 2.0, with requests, responses and notifications.

7. **What is the difference between a request and a notification?**
   A request has an `id` and expects a response. A notification has no `id` and gets no reply.

8. **Name the two standard transports and when to use each.**
   stdio: a local server started as a subprocess. Streamable HTTP: a remote or shared server that many clients reach with a URL.

9. **Why must an stdio server not print to stdout?**
   stdout carries the JSON-RPC messages. Extra text breaks them. Write logs to stderr.

10. **What happens in the `initialize` step?**
    The client and the server agree on the protocol version and the capabilities. Then the client sends `notifications/initialized`.

11. **Which method finds the tools, and which runs one?**
    `tools/list` finds them. `tools/call` runs one.

12. **How does a tool show a failure?**
    A normal result with `"isError": true` and the error text in `content`. Protocol problems use a JSON-RPC `error` object instead.

13. **Why do MCP agents use `ainvoke` and not `invoke`?**
    MCP tools are async. They start processes or use the network.

14. **What changes in the agent code when tools move from `@tool` to an MCP server?**
    Only where the tools come from: `tools = await client.get_tools()`. `create_agent` stays the same.
