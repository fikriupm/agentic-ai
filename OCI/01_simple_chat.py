"""
Your First Agent - Simple Chat (OCI Enterprise AI Agents)
==========================================================
The same Responses API call as OpenAI/01_hello_responses.py,
but the model runs in OCI Generative AI.

Auth: Method 2 (OCI IAM). Your OCI login signs each request, so no API key is needed.
The Free Trial does not allow Generative AI API keys (limit api-key-count = 0).

Before running:
  1. Create a Generative AI project in the Console (Singapore region).
     Put its OCID in .env:  OCI_GENAI_PROJECT_ID=ocid1.generativeaiproject.oc1.ap-singapore-1....
  2. Log in:  .venv/bin/oci session authenticate --profile-name DEFAULT

Run:  uv run --isolated --no-project --with oci-genai-auth --with openai --with python-dotenv python OCI/01_simple_chat.py
"""
import os

import httpx
from dotenv import load_dotenv
from oci_genai_auth import OciSessionAuth
from openai import OpenAI

load_dotenv()

OCI_REGION = "ap-singapore-1"  # the slide uses us-chicago-1
OCI_BASE_URL = (
    f"https://inference.generativeai.{OCI_REGION}"
    f".oci.oraclecloud.com/openai/v1"
)
MODEL = "google.gemini-2.5-flash-lite"  # the slide uses openai.gpt-oss-120b, which Singapore does not have
OCI_PROJECT_ID = os.environ["OCI_GENAI_PROJECT_ID"]

# ── Create Client pointing to OCI
client = OpenAI(
    base_url=OCI_BASE_URL,
    api_key="not-used",
    project=OCI_PROJECT_ID,  # sends the "OpenAI-Project" header from the slide
    http_client=httpx.Client(auth=OciSessionAuth(profile_name="DEFAULT")),
)

# Call the Responses API
response = client.responses.create(
    model=MODEL,
    input="Explain what an AI agent is in one paragraph.",
)
print(f"Response:\n{response.output_text}\n")
