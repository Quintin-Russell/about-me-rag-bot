import logging
from langchain.agents.middleware import before_model

LOGGER_NAME = "about-me-rag-bot"


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)

def init_logger() -> logging.Logger:
    """Configure the app logger once at boot (stored on app.state.logger).
    Code without access to app.state (tools, agent middleware) uses get_logger(),
    which returns this same configured instance."""
    logger = get_logger()
    if not logger.handlers:                       # guard so reruns don't pile up handlers
        _handler = logging.StreamHandler()
        _handler.setFormatter(logging.Formatter(f"%(asctime)s  {LOGGER_NAME}  %(message)s", "%H:%M:%S"))
        logger.addHandler(_handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger

@before_model
def log_model_call(state, _runtime):
    """log each time the agent calls the model. this is where memory, guardrails, or PII filters plug in"""
    get_logger().info("calling the model (%d messages in context)", len(state["messages"]))
