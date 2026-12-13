import os
from groq import Groq
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

# print(my_api_key)
# print(model)

if not my_api_key:
    raise ValueError("API key not found")

client = Groq(api_key = my_api_key)
role ="user"
nessage = {
    "role":role,
    "content":"I love you cutie cam i kiss you"
}
system_role ={
    "role":"system",
    "content":"You are my teacher"
}

#  HERE ADD AI GENERAYED PREVIOUS GIVEN RESPONSE
# assistant_role={
#     "role":"assistant",
#     "content":"i love you too bro"
# }

messages = [system_role,nessage]

response = client.chat.completions.create(model=model,messages=messages)
result = response.choices[0].message.content
print(result)