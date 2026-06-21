import json
from typing import Any
import ollama
from pydantic import BaseModel
from loguru import logger

from src.config import Config


class LLMClient:
    """基于 Ollama 的 LLM 客户端，支持结构化输出."""

    def __init__(self, host: str | None = None, model: str | None = None):
        self.host = host or Config.OLLAMA_HOST
        self.model = model or Config.OLLAMA_MODEL
        self.client = ollama.Client(host=self.host)
        logger.info(f"LLMClient initialized: model={self.model}, host={self.host}")

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2, json_mode: bool = False) -> str:
        """发送聊天请求并返回文本响应."""
        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": temperature},
            }
            if json_mode:
                kwargs["format"] = "json"
            response = self.client.chat(**kwargs)
            content = response.message.content
            logger.debug(f"LLM response: {content[:200]}...")
            return content
        except Exception as e:
            logger.error(f"LLM chat failed: {e}")
            raise

    def extract_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel] | None = None) -> Any:
        """提取结构化 JSON 输出（启用 Ollama JSON mode）."""
        content = self.chat(system_prompt, user_prompt, temperature=0.1, json_mode=True)

        # 尝试从 markdown 代码块中提取 JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            parts = content.split("```")
            if len(parts) >= 3:
                content = parts[1].strip()

        try:
            data = json.loads(content)
            if schema:
                return schema.model_validate(data)
            return data
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}\nContent: {content}")
            raise


class MockLLMClient(LLMClient):
    """Mock LLM 客户端，用于离线测试和演示."""

    def __init__(self):
        self.host = "mock"
        self.model = "mock"
        logger.info("MockLLMClient initialized")

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2, json_mode: bool = False) -> str:
        logger.info("MockLLMClient.chat called")
        sp = system_prompt.lower()

        # Ontology extraction
        if "extract the domain ontology" in sp:
            return json.dumps({
                "classes": [
                    {"name": "Company", "description": "商业组织", "parent": None},
                    {"name": "Person", "description": "个人", "parent": None},
                    {"name": "Product", "description": "商品或服务", "parent": None},
                    {"name": "Platform", "description": "在线平台", "parent": "Product"},
                    {"name": "TechCompany", "description": "科技公司", "parent": "Company"},
                    {"name": "LogisticsCompany", "description": "物流公司", "parent": "Company"},
                    {"name": "FinancialCompany", "description": "金融公司", "parent": "Company"},
                ],
                "properties": [
                    {"name": "FOUNDER", "domain": "Company", "range": "Person", "description": "公司创始人", "is_relation": True},
                    {"name": "CEO", "domain": "Company", "range": "Person", "description": "首席执行官", "is_relation": True},
                    {"name": "COMPETITOR", "domain": "Company", "range": "Company", "description": "竞争关系", "is_relation": True},
                    {"name": "PARENT_COMPANY", "domain": "Company", "range": "Company", "description": "母公司", "is_relation": True},
                    {"name": "HAS_PRODUCT", "domain": "Company", "range": "Product", "description": "拥有产品", "is_relation": True},
                    {"name": "MANAGES", "domain": "Person", "range": "Product", "description": "负责管理", "is_relation": True},
                    {"name": "FOUNDED_YEAR", "domain": "Company", "range": "int", "description": "成立年份", "is_relation": False},
                    {"name": "HEADQUARTERS", "domain": "Company", "range": "string", "description": "总部所在地", "is_relation": False},
                ]
            })

        # Hierarchy refinement
        if "infer meaningful parent-child hierarchy" in sp:
            return json.dumps({
                "classes": [
                    {"name": "Company", "description": "商业组织", "parent": "Organization"},
                    {"name": "Person", "description": "个人", "parent": None},
                    {"name": "Product", "description": "商品或服务", "parent": None},
                    {"name": "Platform", "description": "在线平台", "parent": "Product"},
                    {"name": "TechCompany", "description": "科技公司", "parent": "Company"},
                    {"name": "LogisticsCompany", "description": "物流公司", "parent": "Company"},
                    {"name": "FinancialCompany", "description": "金融公司", "parent": "Company"},
                    {"name": "Organization", "description": "各类组织", "parent": None},
                ]
            })

        # Knowledge extraction (default) - 更丰富的 mock 数据
        return json.dumps({
            "entities": [
                {"name": "阿里巴巴", "class_type": "TechCompany", "properties": {"FOUNDED_YEAR": 1999, "HEADQUARTERS": "杭州"}},
                {"name": "马云", "class_type": "Person", "properties": {}},
                {"name": "张勇", "class_type": "Person", "properties": {}},
                {"name": "蔡崇信", "class_type": "Person", "properties": {}},
                {"name": "蒋凡", "class_type": "Person", "properties": {}},
                {"name": "淘宝", "class_type": "Platform", "properties": {}},
                {"name": "天猫", "class_type": "Platform", "properties": {}},
                {"name": "菜鸟网络", "class_type": "LogisticsCompany", "properties": {}},
                {"name": "阿里云", "class_type": "Product", "properties": {}},
                {"name": "蚂蚁集团", "class_type": "FinancialCompany", "properties": {}},
                {"name": "京东", "class_type": "TechCompany", "properties": {"FOUNDED_YEAR": 2004, "HEADQUARTERS": "北京"}},
                {"name": "刘强东", "class_type": "Person", "properties": {}},
                {"name": "拼多多", "class_type": "TechCompany", "properties": {"FOUNDED_YEAR": 2015, "HEADQUARTERS": "上海"}},
                {"name": "黄峥", "class_type": "Person", "properties": {}},
                {"name": "亚马逊", "class_type": "TechCompany", "properties": {"FOUNDED_YEAR": 1994, "HEADQUARTERS": "西雅图"}},
            ],
            "relations": [
                {"source": "阿里巴巴", "relation": "FOUNDER", "target": "马云"},
                {"source": "阿里巴巴", "relation": "CEO", "target": "张勇"},
                {"source": "阿里巴巴", "relation": "FOUNDER", "target": "蔡崇信"},
                {"source": "阿里巴巴", "relation": "HAS_PRODUCT", "target": "淘宝"},
                {"source": "阿里巴巴", "relation": "HAS_PRODUCT", "target": "天猫"},
                {"source": "阿里巴巴", "relation": "HAS_PRODUCT", "target": "菜鸟网络"},
                {"source": "阿里巴巴", "relation": "HAS_PRODUCT", "target": "阿里云"},
                {"source": "阿里巴巴", "relation": "HAS_PRODUCT", "target": "蚂蚁集团"},
                {"source": "蒋凡", "relation": "MANAGES", "target": "淘宝"},
                {"source": "阿里巴巴", "relation": "COMPETITOR", "target": "京东"},
                {"source": "阿里巴巴", "relation": "COMPETITOR", "target": "拼多多"},
                {"source": "阿里巴巴", "relation": "COMPETITOR", "target": "亚马逊"},
                {"source": "京东", "relation": "FOUNDER", "target": "刘强东"},
                {"source": "拼多多", "relation": "FOUNDER", "target": "黄峥"},
            ]
        })

    def extract_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel] | None = None) -> Any:
        content = self.chat(system_prompt, user_prompt)
        data = json.loads(content)
        if schema:
            return schema.model_validate(data)
        return data
