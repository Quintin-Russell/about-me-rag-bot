from langchain.tools import tool

from agent.helpers.logger import get_logger
from config import settings

def make_search_documents_tool(vector_store):
    @tool
    def search_documents(query: str) -> str:
        """Search the knowledge base for passages relevant to the query.
        Returns the top matching passages, each labeled with its source file."""
        get_logger().info('searching documents for: "%s"', query)
        scored = vector_store.similarity_search_with_relevance_scores(query, k=4)
        results = [doc for doc, score in scored if score >= settings.relevance_threshold]
        if not results:
            get_logger().info("   → no matching passages found")
            return "No matching passages found."
        found = ", ".join(sorted({doc.metadata.get("source", "unknown") for doc in results}))
        get_logger().info("   → %d passage(s) from: %s", len(results), found)
        return "\n\n---\n\n".join(
            f"[source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in results
        )
    return search_documents
