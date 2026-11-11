from chunklet.document_chunker import DocumentChunker
from chunklet.code_chunker import CodeChunker
from chunklet import FileProcessingError
from dotdict import DotDict
from .models import RagDataset, MinimalSource
from pydantic import ValidationError
import json
import re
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
        self.chunk_size = chunk_size
        self.save_dir: Path = Path(save_dir)
        self._chunkers: dict[tuple[str, int], int] = {}
        self._results: list[MinimalSource] = []

    def _get_chunker(self, type: str, size: int):
        key = (type, size)
        if key not in self._chunkers.keys():
            if type == "code":
                self._chunkers[key] = CodeChunker(
                    max_tokens=size,
                    token_counter=character_counter
                )
            else:
                self._chunkers[key] = DocumentChunker(
                    lang="en",
                    overlap_percent=0,
                    max_tokens=size,
                    token_counter=character_counter
                )
        return self._chunkers[key]

    @staticmethod
    def _to_minimal_source(chunks: list[DotDict], path: str) -> list[MinimalSource]:
        results = []
        for chunk in chunks:
            start, end = chunk.metadata.span
            try:
                results.append(MinimalSource(file_path=path,
                                            first_character_index=start,
                                            last_character_index=end).model_dump())
            except ValidationError as e:
                print(f"Validation error on {path} caught: {e.error_count()} error(s)")
                for error in e.errors():
                    attr = error['loc']
                    print(f"{attr[0]}: {error['msg']} [{error['type']}]")
        return results

    def files_chunker(self, paths: list[str], type: Literal["document", "code"]) -> None:
        if type not in ("document", "code"):
            raise TypeError(f"Type '{type}' not recognized for chunking.")

        results: list[MinimalSource] = []
        failed: list[str] = []

        for i, path in enumerate(paths, start=1):
            size = self.chunk_size
            chunks = None
            while size >= 1:
                try:
                    chunker = self._get_chunker(type, size)
                    if type == "code":
                        chunks = chunker.chunk_file(path=path, strict=False)
                    else:
                        with open(path, 'r', encoding='utf-8') as f:
                            text = f.read()
                        # chunks = chunker.chunk_text(text=text)
                        chunks = chunker.chunk_file(path=path)
                    break
                except FileProcessingError as e:
                    print("FileProcessingError:", e)
                    break
                except (Exception, SystemExit):
                    print(f"Failed on #{i}: {Path(path)} -> reducing chunk size by half")
                    size //= 2

            if chunks is None:
                print(f"Giving up on #{i}: {path}")
                failed.append(path)
                continue

            # print(f"---Processed document {i}: {Path(path)} ---")
            results += self._to_minimal_source(chunks, path)

        if failed:
            print(f"{len(failed)} files could not be chunked: {failed}")
        self._results += results

    def make_minimal_source_json(self) -> None:
        self.save_dir.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_dir, 'w') as f:
            json.dump(self._results, f, indent=2)

    @staticmethod
    def exact_span(text: str, content: str):
        words = content.split()
        if not words:
            return None
        pat = re.compile(r"\s+".join(map(re.escape, words)))
        m = pat.match(text) or pat.search(text)
        return m.span() if m else (-1, -1)

    def test(self):
        path = "data/raw/vllm-0.10.1/docs/models/pooling_models.md"
        text = Path(path).read_text()
        chunker = DocumentChunker(
                    lang="en",
                    overlap_percent=0,
                    token_counter=character_counter,
                    max_tokens=self.chunk_size,
                    max_section_breaks=1
                )
        chunks = chunker.chunk_file(path)
        for i, chunk in enumerate(chunks):
            print(f"\nChunk {i} span: {chunk.metadata.span}")
            chunk.metadata.span = self.exact_span(text, chunk.content)
            s, e = chunk.metadata.span
            print("New span:", chunk.metadata.span)
            print(f"content1: {repr(chunk.content)}\ncontent2: {repr(text[s:e])}")
            print(repr(chunk.content) == repr(text[s:e]))
        results = self._to_minimal_source(chunks, path)
        self._results += results

