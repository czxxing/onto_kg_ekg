from pathlib import Path
from typing import Any
import uni_db
from loguru import logger

from src.config import Config
from src.ontology_extractor import OntologySchema, EntityInstance, RelationInstance


class GraphBuilder:
    """基于 uni-db 的知识图谱构建与存储."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or Config.UNI_DB_PATH
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = uni_db.Uni.open(self.db_path)
        self.session = self.db.session()
        logger.info(f"GraphBuilder initialized with db_path={self.db_path}")

    def create_schema(self, ontology: OntologySchema) -> None:
        """根据本体定义创建图数据库的 schema（label + index）."""
        tx = self.session.tx()
        for cls in ontology.classes:
            try:
                self.db.schema().label(cls.name).apply()
                logger.info(f"Created label: {cls.name}")
            except Exception as e:
                logger.debug(f"Label {cls.name}: {e}")

        tx.commit()

        for cls in ontology.classes:
            try:
                self.db.create_scalar_index(cls.name, "name", "btree")
            except Exception:
                pass

        logger.info("Schema creation completed")

    def add_entity(self, entity: EntityInstance) -> None:
        """插入单个实体节点（使用 MERGE 去重），包含数据属性."""
        props_str = ", ".join([f"{k}: ${k}" for k in entity.properties.keys()])
        if props_str:
            props_str = ", " + props_str
        cypher = f"MERGE (n:{entity.class_type} {{name: $name{props_str}}})"

        tx = self.session.tx()
        try:
            q = tx.query_with(cypher).param("name", entity.name)
            for k, v in entity.properties.items():
                q = q.param(k, v)
            q.fetch_all()
            tx.commit()
        except Exception as e:
            logger.warning(f"Failed to add entity {entity.name}: {e}")

    def add_relation(self, relation: RelationInstance) -> None:
        """插入关系边（按名称匹配节点）."""
        cypher = (
            f"MATCH (a {{name: $source}}), (b {{name: $target}}) "
            f"MERGE (a)-[r:{relation.relation}]->(b)"
        )
        tx = self.session.tx()
        try:
            tx.query_with(cypher) \
                .param("source", relation.source) \
                .param("target", relation.target) \
                .fetch_all()
            tx.commit()
        except Exception as e:
            logger.warning(f"Failed to add relation {relation.relation}: {e}")

    def bulk_ingest(self, entities: list[EntityInstance], relations: list[RelationInstance]) -> None:
        """批量写入实体和关系（使用单个事务提升性能），支持实体数据属性."""
        logger.info(f"Bulk ingesting {len(entities)} entities and {len(relations)} relations")
        tx = self.session.tx()
        try:
            for e in entities:
                props_str = ", ".join([f"{k}: ${k}" for k in e.properties.keys()])
                if props_str:
                    props_str = ", " + props_str
                cypher = f"MERGE (n:{e.class_type} {{name: $name{props_str}}})"

                q = tx.query_with(cypher).param("name", e.name)
                for k, v in e.properties.items():
                    q = q.param(k, v)
                q.fetch_all()

            for r in relations:
                cypher = (
                    f"MATCH (a {{name: $source}}), (b {{name: $target}}) "
                    f"MERGE (a)-[r:{r.relation}]->(b)"
                )
                tx.query_with(cypher) \
                    .param("source", r.source) \
                    .param("target", r.target) \
                    .fetch_all()

            tx.commit()
            logger.info("Bulk ingestion completed")
        except Exception as e:
            logger.error(f"Bulk ingestion failed: {e}")

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict]:
        """执行 Cypher 查询，返回字典列表."""
        q = self.session.query_with(cypher)
        if params:
            for k, v in params.items():
                q = q.param(k, v)
        result = q.fetch_all()
        rows = []
        for row in result.rows:
            rows.append(row.to_dict())
        return rows

    def get_statistics(self) -> dict:
        """获取图谱统计信息."""
        try:
            node_result = self.session.query_with("MATCH (n) RETURN count(n) AS cnt").fetch_all()
            rel_result = self.session.query_with("MATCH ()-[r]->() RETURN count(r) AS cnt").fetch_all()
            return {
                "nodes": node_result.rows[0].get("cnt", 0) if node_result.rows else 0,
                "relations": rel_result.rows[0].get("cnt", 0) if rel_result.rows else 0,
            }
        except Exception as e:
            logger.error(f"Failed to get statistics: {e}")
            return {"nodes": 0, "relations": 0}

    def close(self) -> None:
        logger.info("GraphBuilder closed")
