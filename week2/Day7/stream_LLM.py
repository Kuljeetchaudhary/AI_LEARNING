import os
import re
import time
from dotenv import load_dotenv
from pydantic import BaseModel
from groq import Groq

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

if not my_api_key:
    raise ValueError("API key is not found")

client = Groq(api_key = my_api_key)

system_message = {
    "role":"system",
    "content":"you are an expert physics teacher "
}
user_message = {
    "role":"user",
    "content":"what is thermodynamic and priciples of thermodynamics explain details"
}
messages = [system_message,user_message]



#OUTPUT WITHOUT STREAN 
 #  =============================================================


# response = client.chat.completions.create(model=model,messages=messages,temperature=2)
# answer = response.choices[0].message.content
# print(answer)

 #  =============================================================
#OUTPUT WITH STREAM 


stream = client.chat.completions.create(model=model,messages=messages,temperature=2,stream=True)

for chunk in stream:
    content = chunk.choices[0].delta.content
    print(content , end="",flush=True)