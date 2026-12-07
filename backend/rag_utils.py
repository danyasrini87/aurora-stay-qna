
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Generate a grounded hotel-policy answer
def generate(query, retrieved_chunks, model) -> str:
    rules = """
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge or assumptions.
    3. Include relevant conditions, exceptions, deadlines, fees, or approval requirements.
    4. Answer the specific question directly and keep the answer concise and clear.
    5. If property-specific information is unavailable, say that the documents are insufficient and direct the user to the live property profile or property team.
    6. If retrieved information conflicts, identify the conflict and provide the safest documented next step.
    7. If evidence is insufficient, say: "The available policy documents do not contain enough information to answer this question."
    """

    prompt = f"""
    You are an AI assistant answering questions about AuroraStay hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline
def rag(
    query: str,
    k: int = 3,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE")
    )

    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)

    return answer.content, retrieved_chunks
