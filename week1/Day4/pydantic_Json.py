import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

client = Groq(api_key = my_api_key)

class Ticket(BaseModel): 
    name:str
    email:str
    issue:str

schema = Ticket.model_json_schema()

request_format ={
    "type":"json_object"
}

system_prompt = f"""
Extract the personal information from the ticket strictly based on the schema and give a json format {schema}
"""

test = "my name is kuljeet  am from india .last year i bought a iphone and am facing some software issue in the movile i dont know whats wrong with this. I Bought it rom Ecommerce Amazon.my email is abc@gmail.com  when i was born that day its thruday. i recently reas a book about self deciplies.I love to watch movies and listen songs"

role="user"
prompt=f"""
this is a customer ticket.Please extract the personal infromation  from this {test}
"""

message={
    "role":role,
    "content":prompt
}
system_message = {
    "role":"system",
    "content":system_prompt
}

messages = [system_message,message]

response = client.chat.completions.create(model=model,messages=messages,response_format=request_format)
result = response.choices[0].message.content

# print(result)

import json
raw_json = result
data_filtered = json.loads(raw_json)
ticket = Ticket(**data_filtered)


print(ticket.name)
print(ticket.email)
print(ticket.issue)

