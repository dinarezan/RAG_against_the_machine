from chunklet.document_chunker import DocumentChunker
from .models import RagDataset
from pydantic import ValidationError
import json

def character_counter(text: str) -> int:
    return len(text)

chunker = DocumentChunker(
    lang="en",
    max_section_breaks=2,
    max_tokens=2000,
    token_counter=character_counter,
)

def load_dataset(dataset_path: str) -> list[str]:
    try:
        with open(dataset_path, 'r') as f:
            dataset_docs = json.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError from e
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError from e

    try:
        rag = RagDataset(**dataset_docs)
    except ValidationError as e:
        raise ValidationError from e
    except TypeError as e:
        raise ValidationError from e

    paths: list[str] = []
    for q in rag.rag_questions:
        for source in q.sources:
            paths.append(source.file_path)
    print("Paths:\n", paths)
    return paths
