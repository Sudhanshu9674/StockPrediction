import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DOTENV_LOADED_VALUES: dict[str, str] = {}


def get_project_env_path(dotenv_path: str | Path | None = None) -> Path:
    if dotenv_path is None:
        return PROJECT_ROOT / ".env"
    return Path(dotenv_path)


def get_project_env_signature(dotenv_path: str | Path | None = None) -> str:
    path = get_project_env_path(dotenv_path)
    if not path.exists():
        return "dotenv:missing"
    stat = path.stat()
    return f"dotenv:{stat.st_mtime_ns}:{stat.st_size}"


def load_project_env(dotenv_path: str | Path | None = None) -> bool:
    path = get_project_env_path(dotenv_path)
    if not path.exists():
        return False

    loaded_any = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        current_value = os.environ.get(key)
        previous_dotenv_value = _DOTENV_LOADED_VALUES.get(key)
        if current_value is None or current_value == previous_dotenv_value:
            os.environ[key] = value
            _DOTENV_LOADED_VALUES[key] = value
        loaded_any = True

    return loaded_any
