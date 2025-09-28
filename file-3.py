from agents import ModelSettings,OpenAIChatCompletionsModel, AsyncOpenAI, RunConfig,Runner, Agent, function_tool,set_tracing_disabled
import os
from dotenv import load_dotenv

load_dotenv()
set_tracing_disabled(True)

gemini_api_key = os.getenv("GEMINI_API_KEY")


provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)

config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)
@function_tool
def get_weather(city: str) -> str:
    """Get the weather for a given city."""
    return f"The weather in {city} is sunny with a high of 25°C."

@function_tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return f"The sum of {a} and {b} is {a + b}"

Tehreem_Fatima = Agent(
    name="Tehreem Fatima",
    instructions="your name is Tehreem Fatima web developer and learn Agentic Ai"
)

agent_one = Agent(
    name="assistant",
    instructions="You are a help full assistant Tool usage is required.",
    tools=[get_weather],
    handoffs=[Tehreem_Fatima]
)

result = Runner.run_sync(
    agent_one,
    input="Please use your tools tell me the crunnt weather in karachi and who is tehreem fatima",
    run_config=config,
)
print(result.final_output)