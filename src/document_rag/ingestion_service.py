import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings


class IngestionPipeline:
    def __init__(self, index_path: str):
        self.index_path = index_path
        self.embeddings = NVIDIAEmbeddings(model="NV-Embed-QA")
        self.vectorstore = None

    def _initialize_vectorstore(self):
        """Ensure FAISS index is ready (create or load)"""

        if os.path.exists(self.index_path):
            print("FAISS index found → loading...")
            self.vectorstore = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            print("No FAISS index found → will create new one...")
            self.vectorstore = None  # created later after docs ready

    def _load_documents(self, file_paths: List[str]):
        docs = []

        for path in file_paths:
            if not os.path.exists(path):
                print(f"Skipping missing file: {path}")
                continue

            loader = PyPDFLoader(path)
            loaded = loader.load()

            # attach metadata
            for d in loaded:
                d.metadata["source"] = os.path.basename(path)

            docs.extend(loaded)

        return docs

    def _split(self, docs):
        splitter = CharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separator="\n"
        )
        return splitter.split_documents(docs)

    def run(self, file_paths: List[str]):
        # Step 1: ensure index (load or mark for creation)
        self._initialize_vectorstore()

        # Step 2: load + split docs
        print("Loading documents...")
        docs = self._load_documents(file_paths)

        if not docs:
            raise Exception("No valid documents to ingest")

        print(f"Loaded {len(docs)} docs")

        chunks = self._split(docs)
        print(f"Created {len(chunks)} chunks")

        # Step 3: create OR append
        if self.vectorstore is None:
            print("Creating new FAISS index...")
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            print("Appending to existing FAISS index...")
            self.vectorstore.add_documents(chunks)

        # Step 4: persist
        print("Saving FAISS index...")
        self.vectorstore.save_local(self.index_path)

        print("✅ Ingestion done. Index is ready.")