from pathlib import Path
import logging
import os
import uuid


def get_project_root() -> Path:
    abs_script_path = Path(os.path.abspath(__file__))
    parent_dir = abs_script_path.parent
    while parent_dir != abs_script_path.root and parent_dir.name != "qdrant-idioms":
        parent_dir = parent_dir.parent
    return parent_dir


def empty_text_cell(text) -> bool:
    """To check if the value from the pandas cell is empty considering spaces."""
    return not isinstance(text, str) or not text.strip()


def init_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler()
        ]
    )   


def generate_id(item: dict) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{item['idiom_id']}_{item['field']}_{item.get('idx', -1)}"))


if __name__ == "__main__":
    print(get_project_root())