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

def get_current_price(product):
    if product == "Iphone17":
          return 1000
    elif product == "Iphone18":
         return 4000
    else:
         return 0

def calculate(expression):
     try:
          return eval(expression)
     except:
          return "Calc error !"    
  
tools = {
     "get_product_price":get_current_price,
     "calculator":calculate
}

system_prompt = f"""
You are a shopping assistant

You have following tools
get_product_price(product)
calculator(expression)

call the tools exactly like in the same manner

ACTION :get_product_price("iphone18")
#iphone18 is 4000

ACTION:calculator(expression)
calculator(5000-4000)
ans = 5000-1000


IMPORTANT:
Don't assume get_product_price(product = "iphone18)

FOLLOW RULES:
1.don't follow any other expression or criteria to solve the issue
2.call only 1 tool at a time
3.after writing an action stop immediately
4.dont't mixup the working of tools one result is depends on another 
5.keep thing clear
6.decide what to do next first tackling the issue
7.when your work is complete give final answer
8.also take care of insufficient amount

Format:
thoight:what you need to do
Action:tool_name(argument)

when finished 
final answer:your answer
"""

def run_agent(question):
     messages = [
          {
            "role":"system",
            "content":system_prompt
          },
          {
            "role":"user",
            "content":question
          }

     ]

     for step in range(5):
          print("\n---------------")
          print("Enter",step+1)
          print("\n---------------")

          resonse = client.chat.completions.create(
               model = model,
               messages = messages,
               temperature = 0 
          )

          answer = resonse.choices[0].message.content

          print(answer)

          #agent has finished

     if "final answer" in answer:
               return

     match = re.search(
         r"Actioon: \s*(\w+)\((.*?)",
         answer
        )

     if match:
         tool_name = match.group(1)
         tool_input = match.group(2)

         tool_input =  tool_input.strip()
         tool_input = tool_input.strip("")

         if tool_name in tools: 
           tool = tools(tool_name)
           observation = tool(tool_input) 

     else:
         observation = "Tool not found"

         print(
          "observation",observation
        )   


     messages.append({
        "role":"assistant",
        "content":answer
        }) 
     messages.append({
         "role":"user",
        "content":"observation"+str(observation)
        })    
     time.sleep(5)  



prompt = "I have 9000  rupees what is the price of Iphon18 if i bougth one Iphone18 for myself how much i left with "


run_agent(prompt)

     