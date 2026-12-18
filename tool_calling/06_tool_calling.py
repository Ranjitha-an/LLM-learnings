import json
import math
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def calculate_safety_stock(avg_daily_demand: float, lead_time_days: float, service_level_pct: float) -> float:
    """
    Calculate safety stock using the standard formula.
    safety_stock = Z * sqrt(lead_time_days) * avg_daily_demand
    Z-scores: 90%->1.28, 95%->1.65, 98%->2.05, 99%->2.33
    """
    z_map = {90: 1.28, 95: 1.65, 97: 2.05, 98: 2.05, 99: 2.33}
    z = z_map.get(int(service_level_pct), 1.65)
    return round(z * math.sqrt(lead_time_days) * avg_daily_demand, 2)

@tool
def calculate_reorder_point(avg_daily_demand: float, lead_time_days: float, safety_stock: float) -> float:
    """
    Calculate the reorder point (ROP).
    ROP = (avg_daily_demand * lead_time_days) + safety_stock
    """
    return round(avg_daily_demand * lead_time_days + safety_stock, 2)

@tool
def lookup_sku_stock(sku_id: str) -> dict:
    """
    Look up current stock and demand parameters for a SKU from the inventory database.
    Returns: sku_id, sku_name, current_stock, avg_daily_demand, lead_time_days, service_level
    """
    # Simulated DB
    db = {
        "SKU-001": {"sku_name": "Wireless Headphones", "current_stock": 200, "avg_daily_demand": 8,  "lead_time_days": 21, "service_level": 98},
        "SKU-002": {"sku_name": "Bluetooth Speaker", "current_stock": 150, "avg_daily_demand": 12, "lead_time_days": 14, "service_level": 95},
        "SKU-003": {"sku_name": "Smartwatch", "current_stock": 100, "avg_daily_demand": 6,  "lead_time_days": 18, "service_level": 97},
    }
    record = db.get(sku_id.upper())
    if not record:
        return {"error": f"{sku_id} not found"}
    return {"sku_id": sku_id.upper(), **record}

# ── LLM with tools bound ──────────────────────────────────────────────────────
tools = [calculate_safety_stock, calculate_reorder_point, lookup_sku_stock]
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools(tools)

# Map tool name → callable for the dispatch loop
TOOL_MAP = {t.name: t for t in tools}

# ── Simple agent loop ─────────────────────────────────────────────────────────
def run_agent(user_question: str) -> str:
    """Run a single-turn tool-calling agent loop."""
    messages = [HumanMessage(content=user_question)]

    while True:
        response = llm.invoke(messages)
        print('response is: ', response)
        messages.append(response)

        # No tool calls → final answer
        if not response.tool_calls:
            return response.content

        for tc in response.tool_calls:
            print(user_question)
            print(tc["name"], "\n\n")
            tool_name = tc["name"]
            tool_input = tc["args"]
            tool_call = TOOL_MAP[tool_name]
            tool_result = tool_call.invoke(tool_input)
            messages.append(ToolMessage(content=json.dumps(tool_result), tool_call_id=tc["id"]))
            print(f"  [tool] {tc['name']}({tc['args']}) → {tool_result}")

run_agent("What is the safety stock for SKU-001?")
# print(run_agent("What is the reorder point for SKU-001?"))
# print(run_agent("What is the current stock for SKU-001?"))