import pytest
from src.llm import MockLLMClient, LLMClient
from src.ontology import OntologySchema


def test_mock_chat():
    client = MockLLMClient()
    response = client.chat("system prompt", "user prompt")
    assert isinstance(response, str)
    assert len(response) > 0


def test_mock_extract_json_ontology():
    client = MockLLMClient()
    
    system_prompt = "Extract the domain ontology from text."
    user_prompt = "Alibaba was founded by Jack Ma."
    
    result = client.extract_json(system_prompt, user_prompt)
    assert "classes" in result
    assert "properties" in result
    assert len(result["classes"]) > 0


def test_mock_extract_json_knowledge():
    client = MockLLMClient()
    
    system_prompt = "You are a knowledge extraction engine."
    user_prompt = "Extract entities and relations."
    
    result = client.extract_json(system_prompt, user_prompt)
    assert "entities" in result
    assert "relations" in result
    assert len(result["entities"]) > 0


def test_mock_ontology_extraction():
    client = MockLLMClient()
    
    system_prompt = "Extract the domain ontology from text. Output JSON with classes and properties."
    user_prompt = "阿里巴巴由马云创立"
    
    result = client.extract_json(system_prompt, user_prompt, OntologySchema)
    assert isinstance(result, OntologySchema)
    assert len(result.classes) > 0
    assert len(result.properties) > 0


@pytest.mark.ollama
def test_real_ollama_connection():
    """测试与真实 Ollama 服务器的连接."""
    client = LLMClient()
    response = client.chat("You are a helpful assistant.", "Say hello in Chinese.")
    assert isinstance(response, str)
    assert len(response) > 0


@pytest.mark.ollama
def test_real_ollama_json_mode():
    """测试 Ollama JSON 模式输出."""
    client = LLMClient()
    
    system_prompt = "Output ONLY valid JSON with key 'message'."
    user_prompt = "Generate a greeting."
    
    result = client.extract_json(system_prompt, user_prompt)
    assert isinstance(result, dict)
    assert "message" in result


@pytest.mark.ollama
def test_real_ollama_ontology_extraction():
    """测试真实 Ollama 提取本体."""
    client = LLMClient()
    
    system_prompt = (
        "You are an expert ontology engineer. Extract domain ontology as JSON with this exact schema:\n"
        '{"classes": [{"name": string, "description": string, "parent": string|null}], "properties": [{"name": string, "domain": string, "range": string, "description": string, "is_relation": boolean}]}\n'
        "Output ONLY valid JSON."
    )
    user_prompt = "Alibaba was founded by Jack Ma. Tencent competes with Alibaba."
    
    result = client.extract_json(system_prompt, user_prompt, OntologySchema)
    assert isinstance(result, OntologySchema)
    assert len(result.classes) >= 2
    assert len(result.properties) >= 1
