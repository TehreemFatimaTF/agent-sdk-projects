

from agents import RunConfig, set_default_openai_key
import os
from dotenv import load_dotenv

load_dotenv()

# Use the correct key from .env
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not set in environment")

# Tell SDK explicitly
set_default_openai_key(api_key)

# Rest of your code
from agents import OpenAIChatCompletionsModel, AsyncOpenAI, function_tool, Runner, ModelSettings, Agent

provider = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# define tools etc.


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
    return a + b

agent_one = Agent(
    name="Frontend Expert",
    instructions="You are a frontend expert. Whenever possible, use the `add(a, b)` tool by extracting a and b from user input. Tool usage is required.",
    tools=[add],
    model_settings=ModelSettings(tool_choice="required"),
    )


result = Runner.run_sync(
    agent_one,
    input="Please use your add tool: add 4 and 5",
    max_turns=2,
    run_config=config
)


print(result.final_output)