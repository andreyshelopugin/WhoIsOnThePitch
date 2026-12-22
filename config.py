from pathlib import Path

import yaml
from pydantic import BaseModel

# define the absolute base directory for the project
BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "config"


def convert_relative_paths(config_data: dict, base_path: Path) -> dict:
    for key, value in config_data.items():
        if isinstance(value, dict):
            config_data[key] = convert_relative_paths(value, base_path)
        elif isinstance(value, str) and not Path(value).is_absolute():
            config_data[key] = str((base_path / value).resolve())
    return config_data


def load_yaml_config(filename: str) -> dict:
    """Loads a YAML file as a Python dictionary and converts relative paths to absolute."""
    path = CONFIG_DIR / filename
    with open(path, "r") as file:
        config_data = yaml.safe_load(file) or {}
    return convert_relative_paths(config_data, base_path=BASE_DIR)


class Config(BaseModel):
    raw_data: dict
    data: dict
    saved_models: dict


# Load and parse config
config_data = load_yaml_config("params.yml")
config = Config(**config_data)
