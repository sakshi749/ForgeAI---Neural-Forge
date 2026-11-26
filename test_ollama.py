
from langchain_ollama import ChatOllama

# Connect to the locally running Ollama model
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# Send a test question
response = llm.invoke(
    "Explain what an AI agent is in two sentences."
)

print("FORGEAI MODEL CONNECTION SUCCESSFUL")
print(response.content)
