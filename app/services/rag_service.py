import uuid
from typing import Optional, List

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate


class RAGService:
    def __init__(self) -> None:
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=512,
        )
        self.vector_store: Optional[FAISS] = None

    async def ingest_documents(self, documents: List[str]) -> None:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )

        chunks: List[Document] = []
        for text in documents:
            split_texts = text_splitter.split_text(text)
            for chunk_text in split_texts:
                chunk = Document(
                    page_content=chunk_text,
                    metadata={"chunk_id": str(uuid.uuid4())},
                )
                chunks.append(chunk)

        if not chunks:
            self.vector_store = None
            return

        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

    async def ask_question(self, question: str) -> dict:
        if self.vector_store is None:
            raise ValueError("No documents ingested yet.")

        retrieved_docs = self.vector_store.similarity_search(question, k=3)

        context_parts: List[str] = []
        chunk_ids: List[str] = []

        for doc in retrieved_docs:
            context_parts.append(doc.page_content)
            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id is not None:
                chunk_ids.append(chunk_id)

        context = "\n\n".join(context_parts)

        prompt_template = PromptTemplate(
            template=(
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer the question concisely based on the context."
            ),
            input_variables=["context", "question"],
        )

        prompt = prompt_template.format(context=context, question=question)

        # Викликаємо модель
        response = self.llm.invoke(prompt)

        if isinstance(response, str):
            answer_text = response
        else:
            answer_text = getattr(response, "content", None) or getattr(
                response, "generated_text", None
            )
            if answer_text is None and isinstance(response, dict):
                answer_text = response.get("generated_text") or response.get("text")
            if answer_text is None:
                answer_text = str(response)

        return {
            "answer": answer_text,
            "sources": chunk_ids,
        }