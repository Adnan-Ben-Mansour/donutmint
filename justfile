run script *args:
    uv run --env-file .env -m scripts.{{script}} {{args}}

check:
    uv run ruff check .
    uv run ty check .

format:
    uv run ruff format .
    uv run ruff check --fix .

test:
    uv run --env-file .env -m pytest

setup:
    uv sync