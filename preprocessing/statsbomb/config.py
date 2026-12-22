from pathlib import Path

import yaml
from pydantic import BaseModel

# the base directory: the folder of this file
BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "config"


def convert_relative_paths(config_data: dict, base_path: Path) -> dict:
    """
    Recursively converts all relative paths in a dictionary to absolute paths based on base_path.
    """
    for key, value in config_data.items():
        if isinstance(value, dict):
            config_data[key] = convert_relative_paths(value, base_path)  # Recursively process nested dictionaries
        elif isinstance(value, str) and value.startswith("/"):
            config_data[key] = str(base_path / value.lstrip("/"))  # Convert relative to absolute path
    return config_data


def load_yaml_config(filename: str) -> dict:
    """Loads a YAML file as a Python dictionary and converts relative paths to absolute."""
    with open(CONFIG_DIR / filename, "r") as file:
        config_data = yaml.safe_load(file)
    return convert_relative_paths(config_data, BASE_DIR)


class Config(BaseModel):
    """Main configuration with validated fields."""
    statsbomb: dict


config_data = load_yaml_config("params.yml")
config = Config(**config_data)


class StatsBombConfig(BaseModel):
    """StatsBomb-specific configuration."""

    x_min: int = 0
    x_max: int = 120
    y_min: int = 0
    y_max: int = 80

    field_length: int = 105
    field_width: int = 68


sb = StatsBombConfig()
