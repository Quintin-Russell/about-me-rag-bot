from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import BaseTool

from config import settings
from agent.helpers.response_helpers import AnswerWithCitations
from agent.helpers.logger import log_model_call

def build_agent(prompt: str, list_of_tools: Sequence[BaseTool]):
    model = init_chat_model(
        settings.agent_model_name,
        timeout=settings.timeout_limit,
        max_retries=settings.max_retry_limit
    )

    return create_agent(
        model=model,
        tools=list_of_tools,
        system_prompt=prompt,
        response_format=AnswerWithCitations,
        middleware=[log_model_call]
    )
