from .index import load_dataset, Chunker
from pydantic import ValidationError
import json
import fire
from loguru import logger

logger.disable("chunklet")

DATA_INDEX = "data/proccessed/minimal_source.json"
ANSWERED_DOCS = "datasets_public/public/AnsweredQuestions/dataset_docs_public.json"
ANSWERED_CODE = "datasets_public/public/AnsweredQuestions/dataset_code_public.json"


class CLI:
    def index(self,
              max_chunk_size: int = 2000,
              answered_docs: int = ANSWERED_DOCS,
              answered_code: int = ANSWERED_CODE,
              save_dir: str = DATA_INDEX,
              ) -> str:
        answ_docs_paths = load_dataset((answered_docs))
        answ_code_paths = load_dataset((answered_code))
        index = Chunker(max_chunk_size, save_dir)
        # index.files_chunker(answ_docs_paths, "document")
        # index.files_chunker(answ_code_paths, "code")
        index.test()
        index.make_minimal_source_json()


if __name__ == "__main__":
    
    try:
        fire.Fire(CLI)

    except FileNotFoundError as e:
        print("FileNotFoundError:", e)
    except json.JSONDecodeError as e:
        print("JSONDecodeError:", e)
    except ValidationError as e:
        print(f"Validation error caught: {e.error_count()} error(s)")
        for error in e.errors():
            attr = error['loc']
            print(f"{attr[0]}: {error['msg']} [{error['type']}]")
    except TypeError as e:
        print("TypeError:", e)
    except Exception as e:
        print("Unexpected error occured:", e)
    except KeyboardInterrupt:
        print("\nProgram terminated by user.")
