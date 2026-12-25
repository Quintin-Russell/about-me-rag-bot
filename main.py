from contextlib import asynccontextmanager
from http.client import HTTPException
from typing import Literal

from pydantic import Field, BaseModel
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai.chat_models import GoogleRateLimitError

from config import settings
from database.build_database import build_database
from database.get_database import get_database
from agent.helpers.logger import init_logger
from agent.build_agent import build_agent
from agent.tools.search_documents import make_search_documents_tool
from agent.helpers.response_helpers import AnswerWithCitations, Citation, safe_answer

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.logger = init_logger()

    if not settings.db_dir.is_dir():
        app.state.logger.info("no database at %s, building it", settings.db_dir)
        build_database()

    app.state.database = get_database()
    app.state.agent = build_agent(
        settings.system_prompt,
        [make_search_documents_tool(app.state.database)],
    )

    app.state.logger.info("startup complete")

    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=settings.allowed_http_verbs,
    allow_headers=settings.allowed_headers,
)

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)

class AskRequest(BaseModel):
    question: str = Field(description="question asked by user")
    messages: list[ChatMessage] = Field(default_factory=list, description="previous messages in the same thread")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/chat", response_model=AnswerWithCitations)
def get_answer(body: AskRequest, request: Request) -> AnswerWithCitations:
    logger = request.app.state.logger
    logger.info('chat request: "%s" (%d previous messages)', body.question, len(body.messages))

    history = [{"role": m.role, "content": m.content} for m in body.messages]
    if not history or history[-1] != {"role": "user", "content": body.question}:
        history.append({"role": "user", "content": body.question})

    agent = request.app.state.agent
    try:
        answer = agent.invoke({"messages": history})
    except GoogleRateLimitError:
        logger.exception("Gemini rate limit hit")
        raise HTTPException(429,"Too many requests right now, please try again later.")
    except Exception:
        logger.exception(f"Error getting agent response")
        raise HTTPException(503,"The assistant is unavailable, try again shortly")
    return safe_answer(answer)
