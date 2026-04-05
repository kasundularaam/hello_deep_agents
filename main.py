from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

from deepagents import create_deep_agent

import langfuse
from langfuse import observe
from langfuse.langchain import CallbackHandler

from src.instructions.research_agent import RESEARCH_INSTRUCTIONS
from src.tools.search_tool import internet_search


@observe()
def main():
    # Initialize Langfuse CallbackHandler for LangChain integration
    langfuse_handler = CallbackHandler()

    agent = create_deep_agent(
        model="google_genai:gemini-3.1-pro-preview",
        tools=[internet_search],
        system_prompt=RESEARCH_INSTRUCTIONS,
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is langgraph?"}]},
        config={"callbacks": [langfuse_handler]}
    )

    # Print the agent's response
    pprint(result["messages"][-1].content)

if __name__ == "__main__":
    main()
    langfuse.get_client().flush()
