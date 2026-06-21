from typing import Any
from pydantic import BaseModel, Field


class OntologyClass(BaseModel):
    """本体中的类定义."""
    name: str = Field(description="类的名称，如 Person, Company")
    description: str = Field(description="类的简要描述")
    parent: str | None = Field(default=None, description="父类名称，可选")


class OntologyProperty(BaseModel):
    """本体中的属性/关系定义."""
    name: str = Field(description="属性名称，如 works_at, located_in")
    domain: str = Field(description="属性的定义域（源类）")
    range: str = Field(description="属性的值域（目标类或数据类型）")
    description: str = Field(description="属性的简要描述")
    is_relation: bool = Field(default=True, description="是否是实体间关系（False 表示数据属性）")


class OntologySchema(BaseModel):
    """提取出的本体结构."""
    classes: list[OntologyClass] = Field(description="领域中的所有类")
    properties: list[OntologyProperty] = Field(description="类之间的属性/关系")


class EntityInstance(BaseModel):
    """从文本中提取的实体实例."""
    name: str = Field(description="实体名称")
    class_type: str = Field(description="所属类名")
    properties: dict[str, Any] = Field(default_factory=dict, description="实体的数据属性")


class RelationInstance(BaseModel):
    """从文本中提取的关系实例."""
    source: str = Field(description="源实体名称")
    relation: str = Field(description="关系类型")
    target: str = Field(description="目标实体名称")


class ExtractedKnowledge(BaseModel):
    """从单段文本中提取的知识."""
    entities: list[EntityInstance]
    relations: list[RelationInstance]
