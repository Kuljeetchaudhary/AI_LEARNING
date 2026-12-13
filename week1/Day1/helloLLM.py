import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq


load_dotenv()
my_groq_api_key=os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")


if not my_groq_api_key:
    raise ValueError("Api Key is Missing")

client = Groq(api_key = my_groq_api_key)
model = model
role="user"

message={
    "role":role,
    "content":"Who is premanand ji maharaj"
}

messages = [message]

response = client.chat.completions.create(model=model,messages=messages)
print(response.choices[0].message.content)