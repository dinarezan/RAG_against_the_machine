from .index import load_dataset, Index
from pydantic import ValidationError
import json

if __name__ == "__main__":
    try:
        answ_docs_paths = load_dataset(("datasets_public/public/AnsweredQuestions"
                                        "/dataset_docs_public.json"))
        answ_code_paths = load_dataset(("datasets_public/public/AnsweredQuestions"
                                        "/dataset_code_public.json"))
        index = Index()
        # index.files_chunker(answ_docs_paths, "document")
        index.files_chunker(answ_code_paths, "code")

    except FileNotFoundError as e:
        print("FileNotFoundError:", e)
    except json.JSONDecodeError as e:
        print("JSONDecodeError:", e)
    except ValidationError as e:
        print("ValidationError:", e)
    except TypeError as e:
        print("TypeError:", e)
    except Exception as e:
        print("Unexpected error occured:", e)
