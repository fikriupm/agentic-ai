import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

model = init_chat_model(
    "gemini-3.6-flash",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7,
    max_tokens=2000,
)
parser = StrOutputParser()

# Sequential chaining: the output of one step is the input of the next.
# location -> meal -> recipe -> time
# This is the LCEL version of the old LLMChain + SequentialChain slides.

# Step 1: location -> meal
meal_prompt = PromptTemplate.from_template(
    """Your job is to come up with a classic dish from the area that the user suggests.
{location}
YOUR RESPONSE:"""
)

# Step 2: meal -> recipe ({meal} is filled by step 1)
recipe_prompt = PromptTemplate.from_template(
    """Given a meal {meal}, give a short and simple recipe on how to make that dish at home.
YOUR RESPONSE:"""
)

# Step 3: recipe -> time ({recipe} is filled by step 2)
time_prompt = PromptTemplate.from_template(
    """Given the recipe {recipe}, estimate how much time I need to cook it.
YOUR RESPONSE:"""
)

# .assign(meal=...) keeps the keys already in the dict and adds "meal".
# It does the same job as output_key='meal' in the old LLMChain.
overall_chain = (
    RunnablePassthrough.assign(meal=meal_prompt | model | parser)
    | RunnablePassthrough.assign(recipe=recipe_prompt | model | parser)
    | RunnablePassthrough.assign(time=time_prompt | model | parser)
)

result = overall_chain.invoke({"location": "China"})

for key in ["location", "meal", "recipe", "time"]:
    print(f"== {key} ==")
    print(result[key])
    print()
