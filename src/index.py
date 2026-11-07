from chunklet.document_chunker import DocumentChunker
from chunklet.code_chunker import CodeChunker
from dotdict import DotDict
from .models import RagDataset
from pydantic import ValidationError
import json
from typing import Literal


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
    return paths


def character_counter(text: str) -> int:
    return len(text)


class Index:
    def __init__(self):
        self.doc_chunker = DocumentChunker(
            lang="en",
            max_section_breaks=2,
            max_tokens=2000,
            token_counter=character_counter)
        self.code_chunker = CodeChunker(
            max_tokens=2000,
            token_counter=character_counter
        )

    def files_chunker(self, paths: list[str], type: Literal["document", "code"]) -> None:
        if type == 'document':
            chunker = self.doc_chunker
            for i, path in enumerate(paths):
                try:
                    chunks = list(chunker.chunk_file(path=path))
                    print(f"---Processing document {i + 1}: {path}---")
                except BaseException as e:   # not just Exception
                    print(f"Failed on #{i + 1}: {path}")
                    raise
        elif type == 'code':
            chunker = self.code_chunker
            for i, path in enumerate(paths):
                try:
                    chunks = list(chunker.chunk_file(path=path, strict=False))
                    print(f"---Processing document {i + 1}: {path}---")
                except BaseException as e:
                    print(f"Failed on #{i + 1}: {path}")
                    # raise
        else:
            raise TypeError(f"Type '{type}' not recognized for chunking.")
        
