from pathlib import Path
from typing import Iterator
from loguru import logger

from src.config import Config
from src.data_loader import DataLoader
from src.llm_client import LLMClient
from src.ontology_extractor import OntologyExtractor, OntologySchema, ExtractedKnowledge
from src.graph_builder import GraphBuilder


class OntoPipeline:
    """OntoKG / OntoEKG 风格的数据处理管道.\n\n    流程:\n    1. 数据加载与分块\n    2. 本体提取（类 + 属性）\n    3. 层级推理与精化\n    4. 知识实例抽取\n    5. 图谱构建与存储\n    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        extractor: OntologyExtractor | None = None,
        builder: GraphBuilder | None = None,
    ):
        self.llm = llm or LLMClient()
        self.extractor = extractor or OntologyExtractor(self.llm)
        self.builder = builder or GraphBuilder()
        logger.info("OntoPipeline initialized")

    def run(
        self,
        source: Path | str,
        domain_hint: str = "",
        chunk_size: int = 3000,
        pattern: str = "*.txt",
    ) -> dict:
        """执行完整的数据处理流.\n\n        Args:\n            source: 数据文件或目录路径\n            domain_hint: 领域提示词\n            chunk_size: 文本分块大小\n            pattern: 批量加载时的文件匹配模式\n        """
        source = Path(source)

        # --------------------------------------------------------------
        # Step 1: Data Ingestion
        # --------------------------------------------------------------
        logger.info("Step 1: Data Ingestion")
        if source.is_file():
            raw_text = DataLoader.load_text(source)
            texts = DataLoader.chunk_text(raw_text, chunk_size=chunk_size)
        else:
            files = list(DataLoader.load_directory(source, pattern=pattern))
            texts = []
            for _, content in files:
                texts.extend(DataLoader.chunk_text(content, chunk_size=chunk_size))
        logger.info(f"Total chunks: {len(texts)}")

        # --------------------------------------------------------------
        # Step 2: Ontology Extraction (Stage 1 of OntoEKG)
        # --------------------------------------------------------------
        logger.info("Step 2: Ontology Extraction")
        ontology = self.extractor.extract_ontology(texts, domain_hint=domain_hint)

        # --------------------------------------------------------------
        # Step 3: Hierarchy Construction (Stage 2 of OntoEKG)
        # --------------------------------------------------------------
        logger.info("Step 3: Hierarchy Construction")
        ontology = self.extractor.refine_hierarchy(ontology)
        logger.info(f"Final ontology: {len(ontology.classes)} classes, {len(ontology.properties)} properties")

        # --------------------------------------------------------------
        # Step 4: Schema Creation in Graph DB
        # --------------------------------------------------------------
        logger.info("Step 4: Schema Creation")
        self.builder.create_schema(ontology)

        # --------------------------------------------------------------
        # Step 5: Knowledge Instance Extraction & Ingestion
        # --------------------------------------------------------------
        logger.info("Step 5: Knowledge Extraction & Ingestion")
        all_entities = []
        all_relations = []

        for idx, chunk in enumerate(texts):
            logger.info(f"Processing chunk {idx + 1}/{len(texts)}")
            knowledge = self.extractor.extract_knowledge(chunk, ontology)
            all_entities.extend(knowledge.entities)
            all_relations.extend(knowledge.relations)

        # 去重（基于实体名称和类）
        seen = set()
        unique_entities = []
        for e in all_entities:
            key = (e.name, e.class_type)
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)

        self.builder.bulk_ingest(unique_entities, all_relations)

        # --------------------------------------------------------------
        # Step 6: Summary
        # --------------------------------------------------------------
        stats = self.builder.get_statistics()
        logger.info(f"Pipeline finished. Graph stats: {stats}")

        return {
            "ontology": ontology,
            "entities_count": len(unique_entities),
            "relations_count": len(all_relations),
            "graph_stats": stats,
        }

    def query(self, cypher: str, **params) -> list[dict]:
        """对构建好的图谱执行 Cypher 查询."""
        return self.builder.query(cypher, params)
