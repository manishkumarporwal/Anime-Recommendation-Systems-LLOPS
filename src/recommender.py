from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.prompt_template import get_anime_prompt


def _format_docs(docs) -> str:
    """Join retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


class AnimeRecommender:
    """
    Anime recommendation engine using a Groq LLM and a vector store retriever.
    Built with LangChain LCEL (LangChain Expression Language) pipeline.

    Args:
        retriever: A LangChain retriever (e.g., from Chroma vector store).
        api_key (str): Groq API key.
        model_name (str): Name of the Groq model to use.
    """

    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.prompt: ChatPromptTemplate = get_anime_prompt()

        # Modern LCEL-based RAG chain
        self.qa_chain = (
            {
                "context": retriever | _format_docs,
                "input": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def get_recommendation(self, query: str) -> str:
        """
        Run the recommendation chain for a given user query.

        Args:
            query (str): The user's anime preference/question.

        Returns:
            str: The LLM-generated anime recommendation.
        """
        return self.qa_chain.invoke(query)