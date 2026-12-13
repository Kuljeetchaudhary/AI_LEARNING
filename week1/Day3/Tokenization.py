import os
from pathlib import  Path
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

if not my_api_key:
    raise ValueError("API Key is missing")

client = Groq(api_key=my_api_key)
role="user"
prompt = "write an essay on Machine Learning"

message ={
    "role":role,
    "content":prompt
}
message2={
    "role":"assistant",
    "content":"Machine Learning (ML) is a subset of Artificial Intelligence"
}
messages =[message]
response = client.chat.completions.create(messages=messages,model=model)
usage = response.usage
result = response.choices[0].message.content
print(f"prompt token:{usage.prompt_tokens},completion_token:{usage.completion_tokens},total_token:{usage.total_tokens}")
print(f"finish reason:{response.choices[0].finish_reason}")

print(result)
