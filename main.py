#!/usr/bin/env python3
"""OntoKG / OntoEKG 数据处理流入口."""

import argparse
import sys
from pathlib import Path
from loguru import logger

from src.config import Config
from src.llm_client import LLMClient, MockLLMClient
from src.pipeline import OntoPipeline


def setup_logging():
    logger.remove()
    logger.add(
        sys.stderr,
        level=Config.LOG_LEVEL,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )


def main():
    parser = argparse.ArgumentParser(description="OntoKG / OntoEKG 知识图谱构建管道")
    parser.add_argument("--source", "-s", type=Path, default=Config.DATA_DIR / "sample.txt", help="输入数据文件或目录")
    parser.add_argument("--domain", "-d", type=str, default="企业知识图谱", help="领域提示词")
    parser.add_argument("--mock", action="store_true", help="使用 Mock LLM 进行离线测试")
    parser.add_argument("--query", "-q", type=str, default=None, help="构建后执行 Cypher 查询")
    args = parser.parse_args()

    setup_logging()

    if not args.source.exists():
        logger.error(f"Source not found at {args.source}")
        sys.exit(1)

    # 选择 LLM 客户端
    llm = MockLLMClient() if args.mock else LLMClient()
    pipeline = OntoPipeline(llm=llm)

    result = pipeline.run(
        source=args.source,
        domain_hint=args.domain,
        chunk_size=3000,
    )

    print("\n" + "=" * 50)
    print("处理结果汇总")
    print("=" * 50)
    print(f"本体类数量: {len(result['ontology'].classes)}")
    print(f"本体属性数量: {len(result['ontology'].properties)}")
    print(f"实体数量: {result['entities_count']}")
    print(f"关系数量: {result['relations_count']}")
    print(f"图谱节点数: {result['graph_stats']['nodes']}")
    print(f"图谱边数: {result['graph_stats']['relations']}")

    print("\n" + "=" * 50)
    print("本体类定义")
    print("=" * 50)
    for cls in result["ontology"].classes:
        parent = f" (父类: {cls.parent})" if cls.parent else ""
        print(f"  - {cls.name}{parent}: {cls.description}")

    print("\n" + "=" * 50)
    print("本体关系定义")
    print("=" * 50)
    for prop in result["ontology"].properties[:10]:
        print(f"  - {prop.domain} --[{prop.name}]--> {prop.range}: {prop.description}")

    if args.query:
        print("\n" + "=" * 50)
        print(f"用户查询: {args.query}")
        print("=" * 50)
        try:
            query_results = pipeline.query(args.query)
            for row in query_results:
                print(f"  {row}")
        except Exception as e:
            logger.error(f"Query failed: {e}")


if __name__ == "__main__":
    main()
