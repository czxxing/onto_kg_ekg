import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-ollama",
        action="store_true",
        default=False,
        help="Run tests that require Ollama server"
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "ollama: mark tests that require Ollama server"
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-ollama"):
        skip_ollama = pytest.mark.skip(reason="Need --run-ollama option to run")
        for item in items:
            if "ollama" in item.keywords:
                item.add_marker(skip_ollama)
