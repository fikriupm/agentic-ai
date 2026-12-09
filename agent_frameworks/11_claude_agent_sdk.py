"""
Claude Agent SDK (Anthropic) - the same math agent in each library.

The Claude Agent SDK is Claude Code as a Python library.
It uses Claude models only (not Ollama), so it needs your Claude login
or an ANTHROPIC_API_KEY, and each run uses your Claude usage.

Tools are given as an MCP server that runs inside this Python process.
Claude Code names MCP tools "mcp__<server>__<tool>", for example "mcp__math__add".

Run:  uv run --isolated --no-project --with claude-agent-sdk python agent_frameworks/11_claude_agent_sdk.py
"""

import asyncio

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, create_sdk_mcp_server, tool


# A tool gets its arguments as one dict and returns MCP content blocks.
@tool("add", "Add two numbers together.", {"a": float, "b": float})
async def add(args):
    return {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}


@tool("multiply", "Multiply two numbers together.", {"a": float, "b": float})
async def multiply(args):
    return {"content": [{"type": "text", "text": str(args["a"] * args["b"])}]}


math_server = create_sdk_mcp_server(name="math", tools=[add, multiply])

options = ClaudeAgentOptions(
    system_prompt="Use the tools for every calculation.",
    mcp_servers={"math": math_server},
    allowed_tools=["mcp__math__add", "mcp__math__multiply"],  # these tools run without asking
)


async def main():
    async with ClaudeSDKClient(options=options) as client:
        await client.query("What is (3 + 4) multiplied by 5?")
        # The SDK sends messages while the agent works. The last one is the ResultMessage.
        async for message in client.receive_response():
            if isinstance(message, ResultMessage):
                print(message.result)


asyncio.run(main())
