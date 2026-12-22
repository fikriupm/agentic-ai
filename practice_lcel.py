import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = init_chat_model(
    "gemini-3.6-flash",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7,
    max_tokens=2000,
)

# from_template finds {product} and {audience} by itself.
template = PromptTemplate.from_template(
    "Write one short sales sentence for {product}, for {audience}."
)

inputs = {"product": "Oracle AI Database", "audience": "students"}

# 1. WITHOUT LCEL - you pass each output to the next step by hand.
prompt_text = template.format(**inputs)
reply = model.invoke(prompt_text)
print("== Without LCEL ==")
print(reply.content)
print()

# 2. WITH LCEL - the | joins the 3 parts into one chain.
# template output -> model input, model output -> parser input.
chain = template | model | StrOutputParser()

print("== With LCEL: invoke ==")
print(chain.invoke(inputs))
print()

# 3. WHY LCEL - the chain gets batch and stream with no extra code.
print("== With LCEL: batch (3 inputs at the same time) ==")
results = chain.batch([
    {"product": "Oracle AI Database", "audience": "students"},
    {"product": "Oracle AI Database", "audience": "bank managers"},
    {"product": "Oracle AI Database", "audience": "doctors"},
])
for text in results:
    print("-", text)
print()

print("== With LCEL: stream (words appear as they arrive) ==")
for part in chain.stream(inputs):
    print(part, end="", flush=True)
print()
