import tempfile
from src.pipeline import OntoPipeline
from src.llm import MockLLMClient
from src.graph import GraphBuilder


def test_pipeline_run():
    with tempfile.TemporaryDirectory() as tmpdir:
        llm = MockLLMClient()
        builder = GraphBuilder(f"{tmpdir}/test_db")
        pipeline = OntoPipeline(llm=llm, builder=builder)
        
        test_text = "阿里巴巴由马云创立于1999年。京东由刘强东创立于2004年。"
        
        result = pipeline.run(
            source=test_text,
            domain_hint="企业知识图谱",
            chunk_size=3000,
        )
        
        assert "ontology" in result
        assert "entities_count" in result
        assert "relations_count" in result
        assert "graph_stats" in result
        
        assert len(result["ontology"].classes) > 0
        assert len(result["ontology"].properties) > 0
        assert result["entities_count"] > 0
        assert result["relations_count"] > 0
        assert result["graph_stats"]["nodes"] > 0
        assert result["graph_stats"]["relations"] > 0


def test_pipeline_with_file():
    import tempfile
    from pathlib import Path
    
    with tempfile.TemporaryDirectory() as tmpdir:
        llm = MockLLMClient()
        builder = GraphBuilder(f"{tmpdir}/test_db")
        pipeline = OntoPipeline(llm=llm, builder=builder)
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("阿里巴巴由马云创立")
            temp_path = Path(f.name)
        
        try:
            result = pipeline.run(
                source=temp_path,
                domain_hint="企业知识图谱",
                chunk_size=3000,
            )
            
            assert result["entities_count"] > 0
            assert result["relations_count"] > 0
        finally:
            import os
            os.unlink(temp_path)


def test_pipeline_query():
    with tempfile.TemporaryDirectory() as tmpdir:
        llm = MockLLMClient()
        builder = GraphBuilder(f"{tmpdir}/test_db")
        pipeline = OntoPipeline(llm=llm, builder=builder)
        
        test_text = "阿里巴巴由马云创立"
        pipeline.run(source=test_text, domain_hint="企业知识图谱")
        
        result = pipeline.query("MATCH (n) RETURN n.name AS name LIMIT 5")
        assert isinstance(result, list)
        assert len(result) > 0
        assert any(r["name"] == "阿里巴巴" for r in result)


def test_pipeline_multiple_chunks():
    with tempfile.TemporaryDirectory() as tmpdir:
        llm = MockLLMClient()
        builder = GraphBuilder(f"{tmpdir}/test_db")
        pipeline = OntoPipeline(llm=llm, builder=builder)
        
        test_text = "阿里巴巴由马云创立。" * 100
        
        result = pipeline.run(
            source=test_text,
            domain_hint="企业知识图谱",
            chunk_size=50,
        )
        
        assert result["entities_count"] > 0
        assert result["relations_count"] > 0
        assert result["graph_stats"]["nodes"] >= result["entities_count"]
