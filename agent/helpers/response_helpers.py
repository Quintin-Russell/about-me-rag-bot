from agent.helpers.logger import get_logger
from pydantic import Field, BaseModel

class Citation(BaseModel):
    """One piece of evidence behind an answer."""
    source: str = Field(description="The file name the quote came from")
    quote: str = Field(description="The exact sentence(s) copied from that file")


class AnswerWithCitations(BaseModel):
    """What the chatbot must return for every question."""
    answer: str = Field(description="A friendly, complete answer to the question")
    citations: list[Citation] = Field(
        description="Every source passage the answer is based on"
    )

def message_text(message) -> str:
    """Pull plain text out of a message, whatever shape its content is in.
    Gemini returns .content as a list of blocks; this flattens it to a string.
    Used by safe_answer()"""
    content = getattr(message, "content", "") or ""
    if isinstance(content, list):  # some providers return a list of blocks
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content).strip()


def safe_answer(result) -> AnswerWithCitations:
    """Return the agent's structured answer, with a graceful fallback."""
    structured = result.get("structured_response")
    if isinstance(structured, AnswerWithCitations):
        return structured

    messages = result.get("messages", [])
    text = message_text(messages[-1]) if messages else ""

    if text:
        try:
            cleaned = (
                text.strip()
                .removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            return AnswerWithCitations.model_validate_json(cleaned)
        except Exception:
            get_logger().warning("Error parsing response: %.200s", text)
            pass

    return AnswerWithCitations(
        answer=text or "Sorry — I couldn't put together a sourced answer for that. "
                        "Try rephrasing your question.",
        citations=[],
    )
