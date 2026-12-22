import os
import json
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def web_search(query):
    response = tavily_client.search(query=query, search_depth="basic", max_results=3)
    return json.dumps(response["results"])


def calculator(expression):
    allowed = "0123456789+-*/(). %"
    if not all(ch in allowed for ch in expression):
        return "Error: only numbers and + - * / ( ) % are allowed"
    try:
        return str(eval(expression))
    except Exception as e:
        return "Error: " + str(e)


tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate a math expression like (12+8)*3",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "The math expression"}},
                "required": ["expression"],
            },
        },
    },
]

available_functions = {"web_search": web_search, "calculator": calculator}

messages = [
    {"role": "system", "content": "You are a helpful assistant. Use web_search for current facts and calculator for math."}
]

while True:
    user_input = input("YOU: ")
    if user_input in ("exit", "stop"):
        break
    messages.append({"role": "user", "content": user_input})

    while True:
        response = groq_client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print("AI:", msg.content)
            break

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            print("Using tool:", name, args)
            result = available_functions[name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})