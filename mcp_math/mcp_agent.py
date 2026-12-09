"""
MCP Agent - Companion Code

This program demonstrates:
- the same agent as first_agent.py, but the tools come from an MCP server
- how an agent (MCP client) connects to an MCP server and discovers its tools

"""

import asyncio
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------
# STEP 1: Initialize the model (the brain)
# ------------------------------------------------
# SAME AS BEFORE - the model does not change.
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
)

# ------------------------------------------------
# STEP 2: Define Your Tools
# ------------------------------------------------
#
# BEFORE (first_agent.py):
#   Tools were defined right here with @tool decorators.
#   Hardcoded, tightly coupled to this one agent file.
#
#   @tool
#   def add(a: float, b: float) -> float:
#       """Add two numbers together."""
#       return a + b
#
#   @tool
#   def multiply(a: float, b: float) -> float:
#       """Multiply two numbers together."""
#       return a * b
#
#   ... (every tool manually defined)
#   tools = [add, multiply, divide, square_root]
#
#
# AFTER (with MCP):
#   Tools are DISCOVERED from an MCP server at runtime.
#   No @tool decorators. No local function definitions.
#   The server could be local or running on another machine.
#   The SAME server works with Claude, ChatGPT, Cursor, etc.

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent


async def main():
    """
    Main async function - MCP connections are async because
    they involve I/O (spawning processes, network calls).
    """

    # ------------------------------------------------
    # Connect to the MCP Server
    # ------------------------------------------------
    # This is the NEW part. Instead of defining tools locally,
    # we point to an MCP server and let the adapter discover
    # all available tools automatically.
    #
    # The MultiServerMCPClient can connect to MULTIPLE servers
    # at once - imagine combining a math server + a GitHub
    # server + a database server, all in one agent!

    # Get the absolute path to the MCP server script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    server_path = os.path.join(current_dir, "mcp_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                # The MCP server to connect to.
                # sys.executable = the Python that runs this file (your .venv),
                # so the server finds the mcp package.
                "command": sys.executable,
                "args": [server_path],
                "transport": "stdio",  # Local process (stdin/stdout)
            },

            # -- Want MORE tools? Just add more servers! --
            # No code changes to the agent logic needed.
            #
            # "github": {
            #     "command": "npx",
            #     "args": ["-y", "@modelcontextprotocol/server-github"],
            #     "transport": "stdio",
            #     "env": {"GITHUB_TOKEN": os.getenv("GITHUB_TOKEN")},
            # },
            #
            # "weather": {
            #     "url": "http://localhost:8000/mcp",
            #     "transport": "http",  # Remote server
            # },
        }
    )

    # ------------------------------------------------
    # Discover Tools from the MCP Server
    # ------------------------------------------------
    # This is where the magic happens!
    # The client connects to the server, performs the MCP
    # handshake, and auto-discovers all available tools.
    # Each MCP tool is converted into a LangChain tool.
    tools = await client.get_tools()

    print("=" * 55)
    print("MCP Agent - Tools discovered from MCP Server")
    print("=" * 55)
    print(f"\nFound {len(tools)} tools from MCP server:\n")
    for t in tools:
        print(f"  {t.name}: {t.description[:60]}...")
    print()

    # ------------------------------------------------
    # STEP 3: Create the Agent
    # ------------------------------------------------
    # SAME AS BEFORE - the agent creation is identical!
    # The agent doesn't know or care that tools came from MCP.
    # It just sees LangChain tools and uses them normally.
    #
    # Note: the video sets parallel_tool_calls=False for OpenAI models,
    # so they call tools one at a time, in the correct order.
    # Gemini in langchain_google_genai has no such option.

    agent = create_agent(
        model,
        tools=tools,
    )

    # ------------------------------------------------
    # STEP 4: Run the Agent
    # ------------------------------------------------
    # SAME AS BEFORE - the run function is identical,
    # but it uses "await agent.ainvoke" because MCP tools are async.

    async def run_agent(question: str):
        """Run the agent and print the execution trace."""
        print(f"User: {question}")
        print("-" * 50)

        result = await agent.ainvoke({
            "messages": [("user", question)]
        })

        for msg in result["messages"]:
            if msg.type == "human":
                continue
            elif msg.type == "ai":
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"Agent thinks -> calling: {tc['name']}({tc['args']})")
                elif msg.content:
                    print(f"Agent answer: {msg.text}")
            elif msg.type == "tool":
                # Extract clean result from MCP tool response
                content = msg.content
                # MCP returns structured content as a list of dicts
                # e.g. [{'type': 'text', 'text': '120.0', ...}]
                # Extract just the text value for clean display
                if isinstance(content, list):
                    texts = [item["text"] for item in content if isinstance(item, dict) and "text" in item]
                    content = ", ".join(texts) if texts else str(content)
                print(f"Tool result: {content}")

        print("=" * 55)
        print()

    # ------------------------------------------------
    # TEST CASES - Same tests, same results!
    # ------------------------------------------------
    # The agent behavior is identical to first_agent.py.
    # The ONLY difference is where the tools come from.

    # Simple: single tool call
    await run_agent("What is 42 + 58?")

    # Medium: multiple tool calls in sequence
    #   Step 1: multiply(15, 8) -> 120
    #   Step 2: divide(120, 3) -> 40  (not 24!)
    await run_agent("What is 15 multiplied by 8, then divided by 3?")

    # Complex: multi-step reasoning
    await run_agent(
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?"
    )

    # Edge case: error handling
    await run_agent("What is 100 divided by 0?")

    print("MCP Agent demo complete!")
    print()
    print("KEY TAKEAWAY:")
    print("  The agent code barely changed. What changed is WHERE")
    print("  the tools live. They moved from local @tool decorators")
    print("  to a shared MCP server that ANY AI app can use.")


if __name__ == "__main__":
    asyncio.run(main())
