from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic import hub
import os

class RetrievalPipeline:
    def __init__(self, index_path: str):
        self.index_path = index_path
        self.embeddings = NVIDIAEmbeddings(model="NV-Embed-QA")

        self.llm = ChatNVIDIA(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("NVIDIA_API_KEY"),
            temperature=0.7,
            max_tokens=2048,
        )

        self.chain = None

    def load(self):
        print("Loading FAISS index...")
        vectorstore = FAISS.load_local(
            self.index_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        print("Building retrieval chain...")
        prompt = hub.pull("langchain-ai/retrieval-qa-chat")

        combine_chain = create_stuff_documents_chain(
            self.llm,
            prompt
        )

        self.chain = create_retrieval_chain(
            vectorstore.as_retriever(),
            combine_chain
        )

    def query(self, question: str):
        if not self.chain:
            raise Exception("Pipeline not loaded. Call load() first.")

        response = self.chain.invoke({"input": question})
        return response["answer"]