from src.config import Config


def test_config_defaults():
    assert Config.OLLAMA_HOST == "http://localhost:11434"
    assert Config.OLLAMA_MODEL == "qwen2.5:7b"
    assert Config.UNI_DB_PATH == "./graph_db"
    assert str(Config.DATA_DIR).endswith("/data")
    assert Config.LOG_LEVEL == "INFO"


def test_config_is_class():
    assert isinstance(Config, type)


def test_config_has_all_attributes():
    assert hasattr(Config, "OLLAMA_HOST")
    assert hasattr(Config, "OLLAMA_MODEL")
    assert hasattr(Config, "UNI_DB_PATH")
    assert hasattr(Config, "DATA_DIR")
    assert hasattr(Config, "LOG_LEVEL")
