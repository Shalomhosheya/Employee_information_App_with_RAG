import os
import openai
import chromadb
import pypdf
from dotenv import load_dotenv


def test_setup():
    load_dotenv()

    assert openai.__version__
    assert chromadb.__version__
    assert pypdf.__version__
    assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is not set in .env"

    print("OpenAI installed:", openai.__version__)
    print("ChromaDB installed successfully")
    print("PyPDF installed successfully")
    print("Environment configured")


if __name__ == "__main__":
    test_setup()
