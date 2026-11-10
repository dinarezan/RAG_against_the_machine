from chunklet.document_chunker import DocumentChunker
from chunklet.code_chunker import CodeChunker
from dotdict import DotDict
from .models import RagDataset, MinimalSource
from pydantic import ValidationError
import json
from typing import Literal
from pathlib import Path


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


class Chunker:
    def __init__(self, chunk_size: int, save_dir: str):
        self.doc_chunker = DocumentChunker(
            lang="en",
            max_section_breaks=2,
            max_tokens=chunk_size,
            token_counter=character_counter
        )
        self.code_chunker = CodeChunker(
            max_tokens=chunk_size,
            token_counter=character_counter
        )
        self.save_dir: Path = Path(save_dir)

    @staticmethod
    def _to_minimal_source(chunks: list[DotDict], path: str) -> list[MinimalSource]:
        results = []
        text = Path(path).read_text()
        for chunk in chunks:
            for c in chunks:
                if c.metadata["span"] == (-1, -1):
                    print(c.metadata["chunk_num"], c.content in text)
                    print(repr(c.content[:300]))
            start, end = chunk.metadata.span
            try:
                results.append(MinimalSource(file_path=path,
                                            first_character_index=start,
                                            last_character_index=end).model_dump())
            except ValidationError:
                pass
        return results


    def _json_minimal_source(self, srcs: list[MinimalSource]) -> None:
        self.save_dir.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_dir, 'w') as f:
            json.dump(srcs, f, indent=2)

    def files_chunker(self, paths: list[str], type: Literal["document", "code"]) -> None:
        if type not in ("document", "code"):
            raise TypeError(f"Type '{type}' not recognized for chunking.")
        chunker = self.code_chunker if type == "code" else self.doc_chunker
        results: list[MinimalSource] = []
        for i, path in enumerate(paths):
            try:
                if type == "code":
                    chunks = chunker.chunk_file(path=path, strict=False)
                else:
                    chunks = chunker.chunk_file(path=path)
                results += self._to_minimal_source(chunks, path)
                print(f"---Processed document {i + 1}: {path}---")
            except (BaseException, SystemExit):
                print(f"Failed on #{i + 1}: {path} -> plain text fallback")
                text = Path(path).read_text(encoding="utf-8", errors="replace")
                chunks = self.doc_chunker.chunk_text(text=text)
                results += self._to_minimal_source(chunks, path)
                raise
        self._json_minimal_source(results)

