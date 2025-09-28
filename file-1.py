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
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return f"The sum of {a} and {b} is {a + b}"

agent_one = Agent(
    name="Agent",
    instructions="You are a help full assistant. Whenever possible, use the `add(a, b)` tool by extracting a and b from user input. Tool usage is required.",
    tools=[add],
    tool_use_behavior="stop_on_first_tool"
)


result = Runner.run_sync(
    agent_one,
    input="Please use your add tool: add 4 and 5",
    run_config=config,
)
print(result.final_output)