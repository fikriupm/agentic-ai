import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
from pathlib import Path
from dotenv import load_dotenv

script_dir = Path(__file__).resolve().parent
env_path = script_dir / '.env'

load_dotenv(dotenv_path=env_path)

print("OpenAI API Key:", bool(os.getenv("OPENAI_API_KEY")))

# 1. MODELS - The Reasoning Engine
# The "model" is the LLM itself - the part that actually thinks.
# init_chat_model gives ONE interface to every provider: to switch from
# OpenAI to Anthropic or Google, you change only the string below.

from langchain.chat_models import init_chat_model

# model = init_chat_model("gpt-4", temperature=0.7, max_tokens=2000)
model = init_chat_model(
    "gemini-3.6-flash",
    model_provider="google_genai",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7,
    max_tokens=2000,
)


#.invoke is the universal "run it" in langchain. It takes a prompt and returns a response.

response = model.invoke("What is LangChain in one sentence?")  
print("Response from model")
print(response.content)
print()

# 2. PROMPT TEMPLATES - Steering the Model
# A prompt template is a reusable sentence with blanks ({placeholders})
# You fill in later - write the wording once, reuse it many times.

#prompt_template = a single plain text text string
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
simple_template = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} to a complete beginner in 2-3 seantences."
)

#.format() fills the blanks and returns a string ready to send to the model.
formatted = simple_template.format(topic="AI agents")
print("== Formatted Prompt Template ==")
print(formatted)
print()

# ChatPromptTemplate = built from Roles (system, human, ai) which is how
# chat models are designed to work. System sets behavior, human is the user, ai is the model. You can have multiple turns.
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful coding assistant. keep answers concise and to the point."), # give persona
    ("human", "Explain {concept} with a simple python example."),
])

# .format_messages() filss the blanks and returns a list of messages ready to send to the model.
messages = chat_template.format_messages(concept="list comprehensions")
# {concept} in the template is the empty black, and concept="list comprehensions" is you handing it the word that goes in the blank.
print("== Chat Prompt Template Messages ==")
for message in messages:
    print(f"[{message.type}]: {message.content}")
print()

# 3. CHAINS - Connecting components using LCEL (LangChain Expression Language)
# The pipe | glues component into a pipeline. each steps output flows
# into the next, left to right: prompt_template | model | output_parser
# Flow: ChatPromptTemplate -> ChatModel -> String Output Parser

from langchain_core.output_parsers import StrOutputParser

# prompt fills the blanks -> model answers -> output_parser extracts the clean text
# StrOutputParser() is a simple parser that extracts the string content from the model's response.
chain = chat_template | model | StrOutputParser()

# run the chain with a concept to explain with single .invoke()
result = chain.invoke({"concept": "for loops"})
print("== Chain Result ==")
print(result)
print()

# 4. Memory - Giving the model context and remembering past interactions
# Model are stateless - they forget everything between calls
# "Memory" is a way to give the model context and remember past interactions.
# (Modern Langchain) use ChatMessageHistory to store the conversation history, 
# and pass it to the model on each call.
# the old ConversationBufferMemory is deprecated and out of the package

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

# a simple in-memory store that holds the conversation history. You can also use a database or file store.
memory = InMemoryChatMessageHistory()

# hand-build a short conversation so we have something to remember
memory.add_message(HumanMessage(content="My name is Alex and I'm learning LangChain"))
memory.add_message(AIMessage(content="Nice to meet you, Alex! LangChain is a great choice."))
memory.add_message(HumanMessage(content="What tools should I learn first?"))
memory.add_message(AIMessage(content="Start with PromptTemplates and Chains, then move on to tools and Agents."))

print("== Memory Conversation History ==")
for message in memory.messages:
    print(f"[{message.type}]: {message.content}")
print()

# the "placeholder" slot is where the stored message get injected into the
# prompt template. The model sees the conversation history as part of the prompt.
chat_with_memory = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor. use the conversation history to personalize your answers."),
    ("placeholder", "{history}"),
    ("human", "{question}"),

])

chain_with_memory = chat_with_memory | model | StrOutputParser()

# we pass the stored history in alongside the new question.
# watch the model use the context to give a personalized answer. 
# : correctly recall the name Alex and the previous advice.
result_with_memory = chain_with_memory.invoke({
    "history": memory.messages,
    "question": "What was my name again?"
})
print("== Chain with Memory Result ==")
print(result_with_memory)
print()
