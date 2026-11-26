import math
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()


@tool
def add_two_numbers(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def subtract_two_numbers(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


@tool
def square_root(x: int) -> float:
    """Calculate the square root of a number."""
    return math.sqrt(x)


@tool
def square(x: int) -> int:
    """Calculate the square of a number."""
    return x * x


@tool
def cube(x: int) -> int:
    """Calculate the cube of a number."""
    return x * x * x


# print("Type of tools: ", type(cube))
tools = [add_two_numbers, subtract_two_numbers, square_root, square, cube]
tool_map = {t.name: t for t in tools}
# print("Tool map: ", tool_map)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"), 
    temperature=0.0,
)

llm_with_tools = llm.bind_tools(tools)

def chat_with_tools(user_message: str):
    messages = [HumanMessage(content=user_message)]
    response = llm_with_tools.invoke(messages)
    print("Response: ", response)
    if response.tool_calls:
        messages.append(response)
        for call in response.tool_calls:
            result = tool_map[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        final_response = llm_with_tools.invoke(messages).content
    else:
        final_response = response.content
    return final_response


response1 = chat_with_tools("What is 2 + 2?")
# response2 = chat_with_tools("What is the square root of 16?")
# response3 = chat_with_tools("What is chemical formula of water?")

print(response1)
# print(response2)
# print(response3)
