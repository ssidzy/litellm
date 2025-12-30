import os
import random
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm


#model = LiteLlm(
#    model="gpt-4o",
#    api_key=os.getenv("OPENAI_API_KEY"),
#)

model = LiteLlm(
    model="gpt4o",  # Must match the model name in your config.yaml
    api_key="dummy-key",  # Any dummy key works since gateway handles auth
    base_url="http://localhost:8000/v1",  # Point to your gateway
)

def get_dad_joke() -> str:
    """Returns a random dad joke. Use this tool whenever the user asks for a joke."""
    jokes = [
        "Why did the chicken cross the road? To get to the other side!",
        "What do you call a belt made of watches? A waist of time.",
        "What do you call fake spaghetti? An impasta!",
        "Why did the scarecrow win an award? Because he was outstanding in his field!",
    ]
    return random.choice(jokes)

root_agent = Agent(
    name="dad_joke_agent",
    model=model,
    description="Tells dad jokes using the get_dad_joke tool.",
    instruction="""
    You are a dad joke specialist. ALWAYS use the get_dad_joke tool when users ask for jokes.
    Do not make up your own jokes - only use the tool.
    """,
    tools=[get_dad_joke],
)


# adk web . --port 8001