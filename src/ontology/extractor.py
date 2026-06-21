from loguru import logger

from src.llm import LLMClient
from src.ontology.models import (
    OntologyClass, OntologySchema, ExtractedKnowledge
)


class OntologyExtractor:
    """基于 LLM 的本体提取器，参考 OntoEKG 的两阶段管线设计."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()
        self._ontology: OntologySchema | None = None
        logger.info("OntologyExtractor initialized")

    def extract_ontology(self, text_samples: list[str], domain_hint: str = "") -> OntologySchema:
        """从样本文本中提取领域本体（类 + 属性）."""
        combined = "\n\n---\n\n".join(text_samples[:3])

        system_prompt = (
            "You are an expert ontology engineer. "
            "Extract the domain ontology from the provided text as a JSON object. "
            "The JSON must strictly follow this schema:\n"
            "- classes: list of {name, description, parent?}\n"
            "- properties: list of {name, domain, range, description, is_relation}\n"
            "Use Chinese names if the text is in Chinese."
        )

        user_prompt = (
            f"Domain hint: {domain_hint or 'general'}\n\n"
            f"Text samples:\n{combined[:4000]}\n\n"
            "Please output ONLY valid JSON."
        )

        result = self.llm.extract_json(system_prompt, user_prompt, OntologySchema)
        self._ontology = result
        logger.info(f"Extracted {len(result.classes)} classes and {len(result.properties)} properties")
        return result

    def refine_hierarchy(self, ontology: OntologySchema | None = None) -> OntologySchema:
        """利用 LLM 推理类的层级关系并补全缺失的父类."""
        ontology = ontology or self._ontology
        if ontology is None:
            raise ValueError("No ontology available. Run extract_ontology first.")

        classes_json = ontology.model_dump_json(include={"classes"})
        system_prompt = (
            "You are an ontology reasoning engine. "
            "Given a list of classes, infer meaningful parent-child hierarchy relationships. "
            "Output the same list with 'parent' fields filled in where appropriate. "
            "You may add new superclasses if needed. "
            "Return valid JSON with field 'classes'."
        )
        user_prompt = f"Classes:\n{classes_json}\n\nInfer hierarchy and output JSON."

        refined = self.llm.extract_json(system_prompt, user_prompt)
        if "classes" in refined:
            name_map = {c.name: c for c in ontology.classes}
            for rc in refined["classes"]:
                if rc["name"] in name_map:
                    if rc.get("parent"):
                        name_map[rc["name"]].parent = rc["parent"]
                else:
                    new_class = OntologyClass(
                        name=rc["name"],
                        description=rc.get("description", ""),
                        parent=rc.get("parent")
                    )
                    ontology.classes.append(new_class)

        self._ontology = ontology
        logger.info("Hierarchy refinement completed")
        return ontology

    def extract_knowledge(self, text: str, ontology: OntologySchema | None = None) -> ExtractedKnowledge:
        """基于已确认的本体，从文本中提取实体和关系实例."""
        ontology = ontology or self._ontology
        if ontology is None:
            raise ValueError("No ontology available. Run extract_ontology first.")

        ont_summary = (
            f"Classes: {[c.name for c in ontology.classes]}\n"
            f"Properties: {[p.name for p in ontology.properties]}"
        )

        system_prompt = (
            "You are a knowledge extraction engine. "
            "Given a predefined ontology, extract all entity instances and their relations from the text. "
            "Output valid JSON with fields:\n"
            "- entities: list of {name, class_type, properties}\n"
            "- relations: list of {source, relation, target}\n"
            "Only extract entities whose class_type exists in the provided ontology."
        )
        user_prompt = (
            f"Ontology:\n{ont_summary}\n\n"
            f"Text:\n{text[:6000]}\n\n"
            "Extract knowledge as JSON."
        )

        result = self.llm.extract_json(system_prompt, user_prompt, ExtractedKnowledge)
        logger.info(f"Extracted {len(result.entities)} entities and {len(result.relations)} relations")
        return result
