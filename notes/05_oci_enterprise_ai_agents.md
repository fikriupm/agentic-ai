# 5. OCI Enterprise AI Agents (25% of the exam)

Concepts evaluated:

1. Describe OCI Enterprise AI platform services that support the enterprise AI agent lifecycle.
2. Explain how the OCI Enterprise AI Agents service enables agent development, orchestration, and execution.
3. Describe the building blocks of OCI Enterprise AI Agents, including the Responses API, tools, memory, and vector stores.
4. Apply OCI Enterprise AI Agents capabilities to build and run a basic AI agent.
5. Describe deployment and scaling options for OCI Enterprise AI Agents.

Source: the official exam guide "1Z0-1157-26: Agentic AI Foundations Associate".

Where the facts come from:

- **Course**: the course slides, as explained earlier in this project.
- **Docs**: Oracle documentation, read on 2026-12-09, under `https://docs.oracle.com/en-us/iaas/Content/generative-ai/`. Main pages: `agents.htm`, `projects.htm`, `responses-api.htm`, `tool-support.htm`, `conversations-api.htm`, `vector-stores.htm`, `applications.htm`, `agentic-regions.htm`, `get-started-agents.htm`, `limits.htm`.

OCI changes often. If an exam answer and these notes disagree, the newest Oracle docs win.

---

## 5.1 OCI Enterprise AI platform services for the agent lifecycle

### The big picture

Enterprise AI Agents is part of **OCI Generative AI**. The docs title is "Enterprise AI Agents in OCI Generative AI".
OCI gives you the models **and** the platform around the agent: state, tools, hosting, security.

The course slide splits the work in two:

```
 Your users / apps
 ─────────────────────────────────────────────────────────────
 MANAGED BY OCI (the platform)
   hosted endpoints, auto scaling, memory and sessions,
   sandboxed tools (Code Interpreter, Containers),
   logging, monitoring, audit, integrations
 ─────────────────────────────────────────────────────────────
 YOUR AGENT LOGIC (the only part you write)
   instructions and persona, tools, knowledge bases, business outcome
```

The offer: you write only the agent logic. OCI runs everything around it.
Trade-off: less work, but you depend on OCI. Moving to another cloud later is harder.

### Services by lifecycle stage

The docs do not use the words "build, run, deploy, govern, observe". This grouping is to help you remember.

| Stage | OCI service or feature | What it does |
|---|---|---|
| **Choose a model** | OCI Generative AI models: **Chat**, **Embed**, **Rerank** | Chat answers and calls tools. Embed turns text into vectors. Rerank sorts documents by relevance. |
| **Organize** | **Projects** | Hold all agent artifacts: responses, conversations, files, containers and sandboxes |
| **Build** | **Responses API** (OpenAI-compatible) | One API for model calls, tools and the agent loop |
| **Build** | **Tools**: File Search, Code Interpreter, Function Calling, MCP Calling | Let the agent find data, run code, call your code and call MCP servers |
| **Build** | **Conversations API**, short-term and long-term **memory** | Keep context in a conversation and across conversations |
| **Build** | **Files API**, **Vector Stores API** | Upload documents and search them by meaning (RAG) |
| **Run** | **Containers API**, **Sandboxes** | Isolated places to run code safely |
| **Run** | **NL2SQL** | Natural language → SQL on Autonomous AI Database (it only generates SQL) |
| **Deploy** | **Hosted applications** and **deployments** | Run your own agent container, with autoscaling |
| **Deploy** | **On-Demand** or **Dedicated AI Cluster** serving | Shared GPUs, pay per call, or your own GPUs, pay per hour |
| **Govern** | Network (private endpoints, ZPR), Identity (IAM policies), AI behavior (guardrails) | Who can reach it, who may use it, what may go in and out |
| **Observe** | Logging, monitoring, audit | See what the agent did, and who used it |

### The three model types (course)

| Type | Input → output | Job | Example |
|---|---|---|---|
| **Chat** | Text → text | Answer, summarize, write code, call tools | Every agent uses this type |
| **Embed** | Text → vector | Turn meaning into numbers, so a program can compare texts | "refund" and "money back" get similar vectors |
| **Rerank** | Question + documents → each document with a score | Sort documents by how well they answer the question | Pick the best 3 of 20 search results |

RAG flow: documents → Embed → vectors. Question → Embed → 20 similar documents → Rerank → best 3 → Chat model writes the answer.

Oracle hosts models from other companies. Docs list for the agent APIs: Google Gemini 2.5 (Pro, Flash, Flash-Lite), OpenAI gpt-oss (120b, 20b), xAI Grok models. Meta Llama 4 and Cohere models are also in OCI Generative AI. Google and xAI models are "hosted externally".

### Governance: three layers (course)

| Layer | Question | How |
|---|---|---|
| **Network security** | Who can reach the model or agent? | Private endpoints, ZPR (Zero Trust Packet Routing). Not on the public internet. |
| **Identity control** | Who may use it? | IAM policies, per compartment or tenancy. Least privilege. |
| **AI behavior** | What may go in and come out? | Guardrails: content moderation, prompt-injection defense, PII masking |

Example IAM policy for projects (docs):

```
allow group <your-group-name> to use generative-ai-project in compartment <your-compartment>
```

Use `manage generative-ai-project` to create and delete projects. The Quick Start uses `manage generative-ai-family`.

---

## 5.2 How the service enables development, orchestration and execution

### Two approaches, and a hybrid (docs and course)

The docs: "OCI Generative AI provides two main approaches for building enterprise-grade agents, and you can also combine them in a hybrid architecture."

| | 1. Build agents with the **OCI Responses API** | 2. Deploy **hosted agentic applications** |
|---|---|---|
| What you do | Call the API from your app | Put your own agent code in a container. OCI runs it. |
| Who runs the agent loop | OCI, for built-in tools. Your code, for function tools. | Your code (LangChain, OpenAI Agents SDK, ADK, ...) |
| What you deploy | Nothing | A container image |
| Control | Less. You use OCI's tools. | Full. Your own tools, guardrails, handoffs. |
| Effort | Low | Higher |
| In this project | [OCI/oci_first_agent.py](../OCI/oci_first_agent.py) | [OpenAI/08_customer_support.py](../OpenAI/08_customer_support.py), if packaged and deployed |

**Hybrid**: the Responses API does the orchestration, and hosted deployments run custom runtimes.

Simple rule: use approach 1 for a standard agent with built-in tools. Use approach 2 when you already have agent code with your own logic.

### Development

- The API is **OpenAI-compatible**. Existing OpenAI apps "can often be adapted with minimal code changes, typically by updating the base URL, authentication method, and model name" (docs).
- The Quick Start says: use the OpenAI SDK, "not the OCI SDK".
- It also follows the **Open Responses** spec. So it works with the OpenAI SDK, the OpenAI Agents SDK, LangChain, LangGraph, CrewAI and others.
- One interface, one login and one bill for many model providers.

### Orchestration: who runs each tool (docs)

| Tool | Who runs it | Loop |
|---|---|---|
| **Function Calling** (`function`) | **Your application**. "The model doesn't execute the function directly." | You write the loop: run the function, send the result back |
| **MCP Calling** (`mcp`) | **OCI**. "OCI Generative AI communicates directly with remote MCP servers as part of the request workflow." | OCI loops for you |
| **File Search** (`file_search`) | **OCI**. "File retrieval is managed by the platform." | OCI loops for you |
| **Code Interpreter** (`code_interpreter`) | **OCI**, in a managed container | OCI loops for you |

Exam point: built-in tools run inside OCI, so OCI runs the loop. Your own Python functions run on your machine, so your code runs the loop.

### Execution features (docs)

| Feature | What it does | How |
|---|---|---|
| **Service-managed state** | OCI remembers the earlier exchange | `previous_response_id=response.id`. The docs recommend it "for most use cases". |
| **Client-managed state** | You send the full history each time | Send all items in `input` |
| **Streaming** | Text arrives in parts | `stream=True`; `response.output_text.delta` events |
| **Background mode** | Long tasks run without an open connection | `background=True`; then `GET /responses/{id}` for status (`queued`, `in_progress`, ...); `POST /responses/{id}/cancel` |
| **Compaction** | Shrinks a long history to save tokens | `POST /responses/compact`, or automatic with `context_management` (`compact_threshold` at least 1000 tokens) |

Background mode does not make the model faster. It only means you do not wait on an open connection.

---

## 5.3 Building blocks: Responses API, tools, memory, vector stores

### Projects (the container for everything)

Docs: "A project is an OCI resource that organizes agent-specific artifacts ... including responses, conversations, files, containers, and sandboxes."

- A project is **required** for agent tasks on the OpenAI-compatible API.
- Projects are isolated from each other.
- Calls use the project OCID. In the OpenAI client: `project="ocid1.generativeaiproject..."`. This sets the `OpenAI-Project` header.
- Retention settings: **response retention** and **conversation retention** (up to 720 hours).
- Memory settings are chosen when you create the project. Some cannot change later.
- Deleting a project deletes all its responses, conversations, files and containers.
- Limit: 50 projects per tenancy.

### Responses API

| Item | Value |
|---|---|
| Base URL | `https://inference.generativeai.{region}.oci.oraclecloud.com/openai/v1` |
| Main path | `/responses` (also `/responses/compact`) |
| Other compatible APIs | `/conversations`, `/files`, `/vector_stores`, `/containers` |
| Client | The standard `openai` Python client |
| Model ID, On-Demand | The model name, for example `openai.gpt-oss-120b`, `google.gemini-2.5-flash-lite` |
| Model ID, Dedicated | The endpoint OCID of your cluster, in the cluster's region |

Authentication (docs):

| Method | How | Use for |
|---|---|---|
| **API key** | Create an OCI Generative AI API key. Add an IAM policy with `request.principal.type='generativeaiapikey'`. | Tests and early development |
| **IAM** | `pip install oci-genai-auth`. Sign each request with your OCI login (`OciSessionAuth`), or a resource principal. | Production |

Your project uses IAM: a Free Trial cannot create API keys.

### Tools

The docs: "OCI Generative AI supports only the tool types listed here for the Responses API."

| `tools[].type` | Name | What it does |
|---|---|---|
| `function` | Function Calling | The model asks your code to run a function |
| `mcp` | MCP Calling | OCI calls a remote MCP server for the model (Topic 3) |
| `file_search` | File Search | Searches your vector stores (RAG) |
| `code_interpreter` | Code Interpreter | Runs code in an OCI-managed container |
| `x_search`, `code_interpreter` | xAI tools | Only with xAI models. xAI runs them. |

Not Responses API tools:

- **Web search**: not in the OCI tool list (OpenAI's own API has it).
- **NL2SQL**: an "OCI-Native Tool", not a `tools` entry. It uses its own API (`GenerateSqlFromNl`) and a **Semantic Store**. It "generates SQL only and doesn't run the query". You run the SQL through the DBTools MCP Server.

How tools look in a request (OpenAI format, which OCI accepts):

```python
tools = [
    {"type": "function", "name": "add", "description": "Add two numbers.",
     "parameters": {"type": "object",
                    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    "required": ["a", "b"]}},
    {"type": "file_search", "vector_store_ids": ["<vector-store-id>"]},
    {"type": "mcp", "server_label": "docs", "server_url": "https://example.com/mcp"},
]
```

The `file_search` and `mcp` fields above follow the OpenAI format. The OCI pages that were read do not show them in full.

### Memory

| Kind | What it is | How (docs) |
|---|---|---|
| **No memory** (default) | Each call is stateless | Plain `responses.create` |
| **Response chain** | Continue from the last response | `previous_response_id=response.id` |
| **Conversation** (Conversations API) | A stored conversation object that many responses share | `conv = client.conversations.create(...)`, then `responses.create(..., conversation=conv.id)` |
| **Short-term memory** | "The conversation context carried forward within an ongoing conversation" | **Compaction** "summarizes and compresses earlier conversation history". Turn on `short_term_memory_optimization`. |
| **Long-term memory** | "Persistent context across conversations" | "The service extracts key information from conversations and stores it." Scoped to the project. |

Long-term memory controls:

| Parameter | Use |
|---|---|
| `memory_subject_id` | Share long-term memory across conversations, for example for one user |
| `memory_access_policy` | Control a conversation's read and write access to memory |

Short-term vs long-term:

| | Short-term | Long-term |
|---|---|---|
| Lasts | One conversation | Across conversations |
| Holds | The recent messages (compacted when long) | Key facts extracted from conversations |
| Example | "You said ORD-001 earlier in this chat" | "This user prefers email, and their plan is Gold" |
| Set up | At project creation (compaction cannot be turned off later) | At project creation (extraction and embedding models cannot change later) |

In this project: [OpenAI/04_first_agent.py](../OpenAI/04_first_agent.py) has no memory, so question 2 does not remember question 1.

### Vector stores and files

Docs: a vector store "indexes and retrieves data by meaning (semantic similarity)".

```
 1. Upload a file              POST /files
 2. Add it to a vector store   POST /vector_stores/{id}/files   (or /file_batches)
       OCI chunks the text, embeds each chunk and stores the vectors
 3. Search                     POST /vector_stores/{id}/search
       or give the agent the file_search tool
 4. The closest chunks go to the model as context → a grounded answer
```

- The steps are the same as Oracle AI Vector Search in Topic 6: chunk, embed, store, search.
- Up to 5 active connectors per vector store (limits page).

### Containers and sandboxes

| | Containers (Containers API) | Sandboxes |
|---|---|---|
| What | "Sandbox containers to use in agent workflows" | "A managed, temporary Linux workspace with its own files, processes, and network environment" |
| Used by | Code Interpreter | Your application or agent, by ID: upload inputs, run commands, download outputs |
| Lifetime | Expire "after 20 minutes of inactivity" | Each has a lifetime. Snapshots keep files, not running processes. |
| Sizes and extras | 1, 4, 16 or 64 GB | Warm pools keep idle capacity ready |

Why it matters: code from the model runs in an isolated box, not on your servers.

---

## 5.4 Build and run a basic agent

### Quick Start steps (docs)

| # | Step | Detail |
|---|---|---|
| 0 | IAM policy | `allow group <group> to manage generative-ai-family in compartment <compartment>` |
| 1 | Create a project | Name, compartment, retention, optional memory and sandboxes |
| 2 | Choose authentication | API key, or IAM with `oci-genai-auth` |
| 3 | Install the client | `pip install openai` (the OpenAI SDK, not the OCI SDK) |
| 4 | Set the base URL | `https://inference.generativeai.{region}.oci.oraclecloud.com/openai/v1` |
| 5 | Choose a model ID | On-Demand: the model name. Dedicated: the endpoint OCID. |
| 6 | Send the first request | `client.responses.create(model=..., input=...)` |

### The client (from [OCI/oci_first_agent.py:60-70](../OCI/oci_first_agent.py#L60-L70))

```python
import httpx
from openai import OpenAI
from oci_genai_auth import OciSessionAuth

client = OpenAI(
    api_key="not-used",                     # IAM signs the request instead
    base_url=f"https://inference.generativeai.{OCI_REGION}.oci.oraclecloud.com/openai/v1",
    default_headers={"OpenAI-Project": OCI_PROJECT_ID},          # the project OCID
    http_client=httpx.Client(auth=OciSessionAuth(profile_name="DEFAULT")),
)
```

Three things point the OpenAI client at OCI: the region in the URL, the model name and the project OCID.
The project OCID comes from `.env`, not from the code.

### The agent loop with function tools

[OCI/oci_first_agent.py:177-226](../OCI/oci_first_agent.py#L177-L226):

```
1. You → OCI:  question + MATH_TOOLS
2. OCI → You:  function_call multiply(15, 8)        the model only decides
3. You:        run multiply(15, 8) = 120            your code runs the tool
4. You → OCI:  function_call_output "120", previous_response_id
5. OCI → You:  function_call divide(120, 3)
6. You:        run divide = 40
7. You → OCI:  function_call_output "40"
8. OCI → You:  "The answer is 40"                   no function_call → stop
```

- `MATH_TOOLS` is the tool JSON, written by hand.
- `TOOL_DISPATCH` maps a tool name to the real Python function.
- `previous_response_id` is the part OCI manages. You send only the new results.
- With a built-in tool (File Search, MCP, Code Interpreter), OCI does steps 2–7 itself.

### Why this project runs it on Ollama

| Fact | Effect |
|---|---|
| Free Trial: Generative AI limits = 0 | OCI rejects the calls |
| Free Trial: API key count = 0 | The file uses IAM (`OciSessionAuth`) |
| Home region `ap-singapore-1` is **not** in the docs list of agentic regions (9 regions, for example us-chicago-1, us-ashburn-1, eu-frankfurt-1, ap-osaka-1) | Projects and the agent APIs may not work there |

[OCI/oci_first_agent_ollama.py](../OCI/oci_first_agent_ollama.py) runs the same loop on Ollama. Ollama ignores `previous_response_id`, so the file keeps the history itself.

---

## 5.5 Deployment and scaling options

### Hosted applications (docs)

Docs: "An **application** defines the hosted application configuration. A **deployment** runs a specific container image for that application."

Steps:

1. Build a container image of your agent.
2. Push it to **OCI Container Registry**.
3. Create the **application**.
4. Create a **deployment** that points to the image.
5. Run it and make it active.

| Feature | Options |
|---|---|
| **Scaling** | Set a **minimum** and **maximum** number of replicas. Pick an autoscaling metric: concurrent requests, requests per second (RPS), CPU utilization or memory utilization. |
| **Managed storage** | File Storage (fixed 50 GB per attachment), PostgreSQL, OCI Cache, Oracle Autonomous Database. One of each type. |
| **Storage rule** | With persistent File Storage, min and max replicas are both **1** ("one replica in this release"). |
| **Networking** | Public or private endpoints. Outbound traffic goes to the internet by default. "Customer Networking Mode" sends it through your VCN subnet. |
| **Protocols** | HTTP, SSE (`text/event-stream`), WebSocket (`wss://`) |
| **Inbound auth** | Identity domain bearer token, identity domain browser session (OAuth 2.1 with PKCE), OCI IAM request signing, or no authentication |
| **Outbound auth** | The agent is a **resource principal**. The platform gives it a Resource Principal Session Token (RPST). IAM policies grant its access. |

Security note: with "No authentication", "anyone who can reach the endpoint can send requests" (OWASP A01:2025, Broken Access Control).
A resource principal means no secret key is stored in the container (OWASP A07:2025, Authentication Failures).

Limits (docs):

| Item | Default | Max |
|---|---|---|
| Applications per tenancy | 10 | 50 |
| Replicas per application (no File Storage) | 30 | 50 |
| Artifacts per application | 20 | 50 |
| Environment variables per application | 20 | 100 |

### Serving modes for the model (course)

| | On-Demand | Dedicated AI Cluster |
|---|---|---|
| GPU | Shared with other customers | Only yours |
| Cost | Pay for each call | Pay for each hour, also with no calls |
| Speed | Can be throttled when busy. Retry with exponential back-off (1 s, 2 s, 4 s). | Predictable |
| Custom, fine-tuned or imported models | No | Yes (for example imported Qwen3 or Gemma 4) |
| Start | Minutes | Create a cluster and an endpoint first |
| Model retirement | Access stops | The cluster keeps running |
| Best for | Learning, tests, proof of concept | Production with an SLA, very high volume |
| Model ID in code | Model name | Endpoint OCID |

Free Trial: Dedicated AI clusters per tenancy = 0 by default.

### Which option when

| Need | Choose |
|---|---|
| A simple agent with built-in tools, no servers | Responses API, On-Demand |
| Your own framework code (LangChain, Agents SDK) on OCI | Hosted application |
| Many users at busy times | Hosted application with autoscaling (raise max replicas) |
| Steady, very high traffic, or a custom model | Dedicated AI Cluster |
| Long tasks | Background mode |
| No public internet access | Private endpoint, Customer Networking Mode |

---

## Self-check questions

1. **What are the two main approaches to agents in OCI Generative AI?**
   Build agents with the OCI Responses API, or deploy hosted agentic applications. You can combine them (hybrid).

2. **What is an OCI Generative AI project?**
   An OCI resource that holds agent artifacts: responses, conversations, files, containers and sandboxes. It is required for agent tasks.

3. **Which four tool types does the OCI Responses API support?**
   Function Calling, MCP Calling, File Search and Code Interpreter.

4. **Who runs a function tool, and who runs File Search?**
   Your application runs function tools. OCI runs File Search, MCP calls and Code Interpreter.

5. **What changes when you move OpenAI code to OCI?**
   The base URL, the authentication and the model name. You also pass the project OCID.

6. **API key or IAM: which is for production?**
   IAM. The docs say API keys are for testing and early development.

7. **What is the difference between short-term and long-term memory?**
   Short-term keeps context inside one conversation, with compaction when it gets long. Long-term extracts key facts and keeps them across conversations.

8. **What do `memory_subject_id` and `memory_access_policy` do?**
   `memory_subject_id` shares long-term memory across conversations. `memory_access_policy` controls a conversation's read and write access to memory.

9. **What are the steps from a document to a grounded answer with a vector store?**
   Upload the file, add it to a vector store (OCI chunks and embeds it), search by meaning, give the closest chunks to the model.

10. **Does NL2SQL run the SQL?**
    No. It only generates SQL. You run it, for example through the DBTools MCP Server.

11. **What is the difference between an application and a deployment?**
    The application is the configuration. A deployment runs one container image for that application.

12. **How does a hosted application scale?**
    Between a minimum and a maximum number of replicas, based on a metric: concurrent requests, RPS, CPU or memory.

13. **Why can an application with persistent File Storage not scale out?**
    In this release, File Storage supports only one replica. Min and max must both be 1.

14. **On-Demand or Dedicated AI Cluster: which one for a fine-tuned model with an SLA?**
    Dedicated AI Cluster.

15. **What is background mode for, and does it make the model faster?**
    For long tasks: you check the status later. It does not make the model faster.

16. **Name the three governance layers.**
    Network security (private endpoints, ZPR), identity control (IAM policies) and AI behavior (guardrails, PII masking, prompt-injection defense).
