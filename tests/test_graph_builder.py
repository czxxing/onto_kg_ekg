import tempfile
from src.graph import GraphBuilder
from src.ontology import OntologySchema, OntologyClass, OntologyProperty, EntityInstance, RelationInstance


def test_graph_builder_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        assert builder.db_path == f"{tmpdir}/test.db"


def test_create_schema():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[
                OntologyClass(name="Person", description="人"),
                OntologyClass(name="Company", description="公司"),
            ],
            properties=[
                OntologyProperty(name="FOUNDER", domain="Company", range="Person", is_relation=True),
            ]
        )
        
        builder.create_schema(ontology)


def test_add_entity():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[OntologyClass(name="Person", description="人")],
            properties=[]
        )
        builder.create_schema(ontology)
        
        entity = EntityInstance(name="马云", class_type="Person", properties={})
        builder.add_entity(entity)
        
        result = builder.query("MATCH (n:Person) RETURN n.name AS name")
        assert len(result) == 1
        assert result[0]["name"] == "马云"


def test_add_entity_with_properties():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[OntologyClass(name="Company", description="公司")],
            properties=[
                OntologyProperty(name="FOUNDED_YEAR", domain="Company", range="int", is_relation=False),
            ]
        )
        builder.create_schema(ontology)
        
        entity = EntityInstance(
            name="阿里巴巴",
            class_type="Company",
            properties={"FOUNDED_YEAR": 1999}
        )
        builder.add_entity(entity)
        
        result = builder.query("MATCH (n:Company) RETURN n.name AS name, n.FOUNDED_YEAR AS year")
        assert len(result) == 1
        assert result[0]["name"] == "阿里巴巴"
        assert result[0]["year"] == 1999


def test_add_relation():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[
                OntologyClass(name="Person", description="人"),
                OntologyClass(name="Company", description="公司"),
            ],
            properties=[
                OntologyProperty(name="FOUNDER", domain="Company", range="Person", is_relation=True),
            ]
        )
        builder.create_schema(ontology)
        
        builder.add_entity(EntityInstance(name="马云", class_type="Person"))
        builder.add_entity(EntityInstance(name="阿里巴巴", class_type="Company"))
        builder.add_relation(RelationInstance(source="阿里巴巴", relation="FOUNDER", target="马云"))
        
        result = builder.query("MATCH (a)-[r:FOUNDER]->(b) RETURN a.name AS source, b.name AS target")
        assert len(result) == 1
        assert result[0]["source"] == "阿里巴巴"
        assert result[0]["target"] == "马云"


def test_bulk_ingest():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[
                OntologyClass(name="Person", description="人"),
                OntologyClass(name="Company", description="公司"),
            ],
            properties=[
                OntologyProperty(name="FOUNDER", domain="Company", range="Person", is_relation=True),
            ]
        )
        builder.create_schema(ontology)
        
        entities = [
            EntityInstance(name="马云", class_type="Person"),
            EntityInstance(name="阿里巴巴", class_type="Company"),
            EntityInstance(name="刘强东", class_type="Person"),
            EntityInstance(name="京东", class_type="Company"),
        ]
        relations = [
            RelationInstance(source="阿里巴巴", relation="FOUNDER", target="马云"),
            RelationInstance(source="京东", relation="FOUNDER", target="刘强东"),
        ]
        
        builder.bulk_ingest(entities, relations)
        
        stats = builder.get_statistics()
        assert stats["nodes"] >= 4
        assert stats["relations"] >= 2


def test_query():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[OntologyClass(name="Person", description="人")],
            properties=[]
        )
        builder.create_schema(ontology)
        
        builder.add_entity(EntityInstance(name="马云", class_type="Person"))
        
        result = builder.query("MATCH (n:Person) RETURN n.name AS name")
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["name"] == "马云"


def test_get_statistics():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        stats = builder.get_statistics()
        assert isinstance(stats, dict)
        assert "nodes" in stats
        assert "relations" in stats


def test_merge_deduplication():
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = GraphBuilder(f"{tmpdir}/test.db")
        
        ontology = OntologySchema(
            classes=[OntologyClass(name="Person", description="人")],
            properties=[]
        )
        builder.create_schema(ontology)
        
        builder.add_entity(EntityInstance(name="马云", class_type="Person"))
        builder.add_entity(EntityInstance(name="马云", class_type="Person"))
        
        result = builder.query("MATCH (n:Person) RETURN count(n) AS cnt")
        assert result[0]["cnt"] == 1
