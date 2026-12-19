
import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()

# 1. Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Knowledge Base
documents = [
    """
    You are an employee at an IT company.

    You have a handsome salary.

    You get 24 days of leave per year from the company.
    Other leaves depend on festivals and other scenarios.

    No one can take the whole leave quota at once.

    You have 3 office days on Tuesday, Thursday and Friday.

    Work from home is available on Monday and Saturday if willing to do so.
    """
]

# 3. Cosine Similarity
def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return np.dot(a, b) / denominator


# 4. Document Embeddings
document_embedding = embedding_model.encode(documents)


# 5. User Query
query = """
What are the working conditions in your company?
Can I work from office on Monday?
"""


# 6. Query Embedding
query_embedding = embedding_model.encode(query)


# 7. Retrieval
def retrieve(embedding):
    scores = []

    for doc_embedding, doc_text in zip(document_embedding, documents):

        similarity = cosine_similarity(embedding, doc_embedding)

        scores.append((float(similarity), doc_text))

    scores.sort(key=lambda x: x[0], reverse=True)

    best_score, context = scores[0]

    return best_score, context


# 8. Groq Configuration
my_api_key = os.getenv("GROQ_API_KEY")
llm_model = os.getenv("MODEL")

if not my_api_key or not llm_model:
    raise ValueError("GROQ_API_KEY or MODEL is missing")

client = Groq(api_key=my_api_key)


# 9. LLM Call
def ask_LLM(context, query):

    system_prompt = f"""
    You are an employee assistant.

    Answer the user's question using ONLY the provided context.

    If the answer is not available in the context,
    clearly say that the information is not available.

    Do not hallucinate.

    Keep your answer concise.

    CONTEXT:
    {context}
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": query
        }
    ]

    response = client.chat.completions.create(
        model=llm_model,
        messages=messages
    )

    return response.choices[0].message.content


# 10. Complete RAG Pipeline
score, context = retrieve(query_embedding)

print("Similarity Score:", score)

LLM_RESPONSE = ask_LLM(context, query)

print("\nLLM RESPONSE:")
print(LLM_RESPONSE)
