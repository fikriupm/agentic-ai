"""
Multi-Server MCP Agent - Companion Code

This program demonstrates:
- one agent that uses tools from 2 MCP servers at the same time
- Oracle's OCI Usage server (Oracle wrote it) + our math server (we wrote it)

"""

import asyncio
import os
import sys
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# ------------------------------------------------
# STEP 1: Initialize the model (the brain)
# ------------------------------------------------
model = init_chat_model(
    "qwen3:8b",
    model_provider="ollama",
    reasoning=False,
)

# ------------------------------------------------
# STEP 2: List all MCP servers in one client
# ------------------------------------------------
# Each entry is one server. To add a server, add one entry.
math_server_path = Path(__file__).parent.parent / "mcp_math" / "mcp_server.py"

client = MultiServerMCPClient(
    {
        # Server 1: Oracle wrote it. uvx downloads and runs it.
        "oci_usage": {
            "command": "uvx",
            "args": ["oracle.oci-usage-mcp-server"],
            "transport": "stdio",
            "env": {**os.environ, "OCI_CONFIG_PROFILE": "DEFAULT"},
        },
        # Server 2: we wrote it, in mcp_math/.
        "math": {
            "command": sys.executable,
            "args": [str(math_server_path)],
            "transport": "stdio",
        },
    }
)


# When OCI has no data, the tool result is empty and the model guesses.
# This hook puts a clear sentence in its place.
@wrap_tool_call
async def explain_empty_result(request, handler):
    result = await handler(request)
    if not result.content:
        result.content = "The tool returned no data (empty list)."
    return result


async def run_agent(agent, question):
    """Ask one question and print which tool the agent chose."""
    print(f"User: {question}")
    print("-" * 50)
    result = await agent.ainvoke({"messages": [("user", question)]})
    for msg in result["messages"]:
        if msg.type == "ai" and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"Agent calls: {tc['name']}({tc['args']})")
        elif msg.type == "tool":
            print(f"Tool result: {str(msg.content)[:300]}")
    print(f"Agent answer: {result['messages'][-1].text}")
    print()


async def main():
    tenancy_ocid = os.getenv("OCI_TENANCY_OCID")
    if not tenancy_ocid:
        sys.exit("Set OCI_TENANCY_OCID in your .env file.")

    # ------------------------------------------------
    # STEP 3: Discover tools from ALL servers
    # ------------------------------------------------
    # One call, one list. The agent does not know which server a tool comes from.
    tools = await client.get_tools()
    print(f"Found {len(tools)} tools from 2 MCP servers:")
    for t in tools:
        print(f"  {t.name}")
    print()

    # ------------------------------------------------
    # STEP 4: Create the agent - SAME AS BEFORE
    # ------------------------------------------------
    agent = create_agent(
        model,
        tools=tools,
        system_prompt="Answer only from tool results. If a tool returns no data, say so. Do not invent numbers.",
        middleware=[explain_empty_result],
    )

    # ------------------------------------------------
    # STEP 5: Ask questions - the agent picks the right server's tool
    # ------------------------------------------------
    # Question 1 needs the math server.
    await run_agent(agent, "What is 15 multiplied by 8?")

    # Question 2 needs Oracle's server.
    this_month = date.today().replace(day=1)
    last_month = (this_month - timedelta(days=1)).replace(day=1)
    await run_agent(
        agent,
        f"My tenancy OCID is {tenancy_ocid}. "
        f"What was my OCI cost from {last_month}T00:00:00Z to {this_month}T00:00:00Z, "
        "grouped by service? Use compartment_depth 1.",
    )


if __name__ == "__main__":
    asyncio.run(main())