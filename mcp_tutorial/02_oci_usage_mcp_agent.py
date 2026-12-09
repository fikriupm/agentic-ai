"""
OCI Usage MCP Agent - Companion Code

This program demonstrates:
- how to use an MCP server that someone else wrote (Oracle), not one we wrote
- the agent discovers Oracle's tool and asks OCI for cost data

ARCHITECTURE
------------
  +-------------------+   stdio   +---------------------------+   HTTPS   OCI Usage API
  | this Python file  | <-------> | oracle.oci-usage-mcp-     | <-------> (RequestSummarizedUsages)
  | (the MCP client)  |           | server (Oracle's code)    |
  +-------------------+           +---------------------------+

"""

import asyncio
import csv
import os
import sys
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

# ------------------------------------------------
# STEP 1: Initialize the model (the brain)
# ------------------------------------------------
# model = init_chat_model(
#     "gemini-3.5-flash-lite",
#     model_provider="google_genai",
#     api_key=os.getenv("GEMINI_API_KEY"),
# )
# model = init_chat_model(
#     "llama3.1:8b",
#     model_provider="ollama",
# )
model = init_chat_model(
    "qwen3:8b",
    model_provider="ollama",
    reasoning=False,
)

# ------------------------------------------------
# STEP 2: Describe how to start Oracle's MCP server
# ------------------------------------------------
# We did not write this server. uvx downloads it from PyPI and runs it.
# The server needs Python 3.13+, and uvx gets that Python for us.
#
# env: the server reads your OCI login from ~/.oci/config.
# We pass os.environ too, so the server still has PATH and HOME.
server_params = StdioServerParameters(
    command="uvx",
    args=["oracle.oci-usage-mcp-server"],
    env={**os.environ, "OCI_CONFIG_PROFILE": "DEFAULT"},
)


# When OCI has no data, the MCP tool result is an empty list.
# The model then sees an empty message and guesses an answer.
# This hook runs after each tool call and puts a clear sentence in its place.
@wrap_tool_call
async def explain_empty_result(request, handler):
    result = await handler(request)
    if not result.content:
        result.content = "The tool returned no data (empty list)."
    return result


def save_daily_cost_csv(rows, path):
    """Write one line per day and service. The rows come from the tool, not from the model."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "service", "cost", "currency"])
        for row in rows:
            writer.writerow([
                row.get("time_usage_started", "")[:10],
                row.get("service"),
                row.get("computed_amount"),
                row.get("currency"),
            ])


async def main():
    tenancy_ocid = os.getenv("OCI_TENANCY_OCID")
    if not tenancy_ocid:
        sys.exit("Set OCI_TENANCY_OCID in your .env file.")

    # ------------------------------------------------
    # STEP 3: Connect and discover tools
    # ------------------------------------------------
    # stdio_client starts the server as a subprocess.
    # ClientSession does the MCP handshake.
    # load_mcp_tools turns each MCP tool into a LangChain tool.
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)

            print(f"Found {len(tools)} tools from the OCI Usage MCP server:")
            for t in tools:
                print(f"  {t.name}: {t.description[:60]}...")
            print()

            # ------------------------------------------------
            # STEP 4: Create and run the agent
            # ------------------------------------------------
            # SAME AS BEFORE - the agent does not know the tool came from Oracle.
            # The system prompt tells a small model not to fill gaps with made-up data.
            agent = create_agent(
                model,
                tools=tools,
                system_prompt="Answer only from tool results. If a tool returns no data, say so. Do not invent numbers.",
                middleware=[explain_empty_result],
            )

            # The model does not know today's date or OCI's rules, so we give them.
            # OCI rejects compartment_depth below 1.
            # is_aggregate_by_time false keeps one row per day (true sums the whole period).
            # The API wants midnight UTC times, e.g. 2026-11-01T00:00:00Z.
            this_month = date.today().replace(day=1)
            last_month = (this_month - timedelta(days=1)).replace(day=1)
            question = (
                f"My tenancy OCID is {tenancy_ocid}. "
                f"What was my daily OCI cost from {last_month}T00:00:00Z to {this_month}T00:00:00Z, "
                "grouped by service? Use compartment_depth 1 and is_aggregate_by_time false."
            )

            print(f"User: {question}")
            print("-" * 50)
            result = await agent.ainvoke({"messages": [("user", question)]})

            cost_rows = []
            for msg in result["messages"]:
                if msg.type == "ai" and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"Agent calls: {tc['name']}({tc['args']})")
                # Print what OCI really returned, so you can check the answer.
                elif msg.type == "tool":
                    print(f"Tool result: {str(msg.content)[:300]}")
                    # The artifact holds the server's rows as Python dicts.
                    # An error result has no artifact, so it adds no rows.
                    if msg.artifact:
                        cost_rows.extend(msg.artifact["structured_content"]["result"])
            print(f"Agent answer: {result['messages'][-1].text}")

            # ------------------------------------------------
            # STEP 5: Save the daily cost to a CSV file
            # ------------------------------------------------
            csv_path = Path(__file__).with_name("oci_daily_cost_agent.csv")
            save_daily_cost_csv(cost_rows, csv_path)
            print(f"\nSaved {len(cost_rows)} rows to {csv_path.name}")


if __name__ == "__main__":
    asyncio.run(main())
