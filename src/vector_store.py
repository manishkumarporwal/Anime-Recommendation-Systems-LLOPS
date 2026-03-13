from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

from dotenv import load_dotenv
load_dotenv()


class VectorStoreBuilder:
    """
    Builds and persists a Chroma vector store from a processed anime CSV file.

    Args:
        csv_path (str): Path to the processed CSV containing 'combined_info'.
        persist_dir (str): Directory to persist the Chroma vector store.
    """

    def __init__(self, csv_path: str, persist_dir: str = "chroma_db"):
        self.csv_path = csv_path
        self.persist_dir = persist_dir
        # FastEmbed runs purely on ONNX, skipping the need for PyTorch which is unavailable in Py3.13
        self.embedding = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    def build_and_save_vectorstore(self):
        """Load CSV, split documents, embed, and persist the vector store."""
        loader = CSVLoader(
            file_path=self.csv_path,
            encoding="utf-8",
            metadata_columns=[]
        )
        data = loader.load()

        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = splitter.split_documents(data)

        db = Chroma.from_documents(
            texts, self.embedding, persist_directory=self.persist_dir
        )
        db.persist()
        return db

    def load_vector_store(self):
        """Load an existing persisted Chroma vector store."""
        return Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embedding
        )