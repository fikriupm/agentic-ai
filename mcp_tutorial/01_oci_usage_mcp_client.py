"""
OCI Usage MCP Client - Companion Code

This program demonstrates:
- how to connect to an MCP server that someone else wrote (Oracle), not one we wrote
- how the client discovers the server's tools, with no model and no agent

ARCHITECTURE
------------
  +-------------------+   stdio   +---------------------------+   HTTPS   OCI Usage API
  | this Python file  | <-------> | oracle.oci-usage-mcp-     | <-------> (RequestSummarizedUsages)
  | (the MCP client)  |           | server (Oracle's code)    |
  +-------------------+           +---------------------------+

"""

import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ------------------------------------------------
# STEP 1: Describe how to start Oracle's MCP server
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


async def main():
    # ------------------------------------------------
    # STEP 2: Connect and discover tools
    # ------------------------------------------------
    # stdio_client starts the server as a subprocess.
    # ClientSession does the MCP handshake.
    # list_tools asks the server which tools it has, with their argument schemas.
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.list_tools()

            print(f"Found {len(response.tools)} tools from the OCI Usage MCP server:\n")
            for tool in response.tools:
                print(f"Tool: {tool.name}")
                print("Arguments:")
                for name, schema in tool.inputSchema["properties"].items():
                    required = "required" if name in tool.inputSchema.get("required", []) else "optional"
                    print(f"  {name} ({required}): {schema.get('description', '')[:80]}")


if __name__ == "__main__":
    asyncio.run(main())
