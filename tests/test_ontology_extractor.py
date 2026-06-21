from src.ontology import (
    OntologyExtractor, OntologySchema, OntologyClass, OntologyProperty,
    ExtractedKnowledge, EntityInstance, RelationInstance
)
from src.llm import MockLLMClient


class TestOntologyExtractor:
    """OntologyExtractor 单元测试，验证 OntoEKG 两阶段管线和 OntoKG 路由逻辑."""

    def setup_method(self):
        self.llm = MockLLMClient()
        self.extractor = OntologyExtractor(self.llm)

    def test_extract_ontology_structure(self):
        """验证本体提取的结构完整性."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        assert isinstance(ontology, OntologySchema)
        assert len(ontology.classes) == 7
        assert len(ontology.properties) == 8

    def test_extract_ontology_class_names(self):
        """验证提取的类名称."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        class_names = {c.name for c in ontology.classes}
        expected_classes = {"Company", "Person", "Product", "Platform", 
                           "TechCompany", "LogisticsCompany", "FinancialCompany"}
        assert class_names == expected_classes

    def test_extract_ontology_class_descriptions(self):
        """验证类描述不为空."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        for cls in ontology.classes:
            assert cls.description is not None
            assert len(cls.description) > 0

    def test_extract_ontology_properties_structure(self):
        """验证属性结构完整性."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        for prop in ontology.properties:
            assert prop.name is not None
            assert prop.domain is not None
            assert prop.range is not None
            assert prop.description is not None
            assert isinstance(prop.is_relation, bool)

    def test_extract_ontology_relation_properties(self):
        """验证 OntoKG 关系属性识别（is_relation=True）."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        relation_props = [p for p in ontology.properties if p.is_relation]
        relation_names = {p.name for p in relation_props}
        
        expected_relations = {"FOUNDER", "CEO", "COMPETITOR", "PARENT_COMPANY", 
                              "HAS_PRODUCT", "MANAGES"}
        assert relation_names == expected_relations

    def test_extract_ontology_intrinsic_properties(self):
        """验证 OntoKG 内在属性识别（is_relation=False）."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        intrinsic_props = [p for p in ontology.properties if not p.is_relation]
        intrinsic_names = {p.name for p in intrinsic_props}
        
        expected_intrinsic = {"FOUNDED_YEAR", "HEADQUARTERS"}
        assert intrinsic_names == expected_intrinsic

    def test_extract_ontology_property_domain_range(self):
        """验证属性的定义域和值域正确性."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        founder_prop = next(p for p in ontology.properties if p.name == "FOUNDER")
        assert founder_prop.domain == "Company"
        assert founder_prop.range == "Person"
        
        founded_year_prop = next(p for p in ontology.properties if p.name == "FOUNDED_YEAR")
        assert founded_year_prop.domain == "Company"
        assert founded_year_prop.range == "int"

    def test_extract_ontology_empty_text(self):
        """验证空文本输入时的处理."""
        ontology = self.extractor.extract_ontology([""])
        
        assert isinstance(ontology, OntologySchema)
        assert len(ontology.classes) > 0

    def test_refine_hierarchy_adds_parent(self):
        """验证层次推理能正确添加父类关系."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        self.extractor.refine_hierarchy(ontology)
        
        company_cls = next(c for c in ontology.classes if c.name == "Company")
        assert company_cls.parent == "Organization"
        
        tech_company_cls = next(c for c in ontology.classes if c.name == "TechCompany")
        assert tech_company_cls.parent == "Company"
        
        platform_cls = next(c for c in ontology.classes if c.name == "Platform")
        assert platform_cls.parent == "Product"

    def test_refine_hierarchy_adds_new_class(self):
        """验证层次推理能添加新的父类."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        self.extractor.refine_hierarchy(ontology)
        
        class_names = {c.name for c in ontology.classes}
        assert "Organization" in class_names

    def test_refine_hierarchy_no_parent_for_person(self):
        """验证 Person 类没有父类."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        self.extractor.refine_hierarchy(ontology)
        
        person_cls = next(c for c in ontology.classes if c.name == "Person")
        assert person_cls.parent is None

    def test_refine_hierarchy_preserves_existing_classes(self):
        """验证层次推理不破坏原有类定义."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        original_classes = {c.name: c.description for c in ontology.classes}
        
        self.extractor.refine_hierarchy(ontology)
        
        for cls in ontology.classes:
            if cls.name in original_classes:
                assert cls.description == original_classes[cls.name]

    def test_refine_hierarchy_without_extract_ontology(self):
        """验证未提取本体时调用 refine_hierarchy 抛出异常."""
        extractor = OntologyExtractor(self.llm)
        
        try:
            extractor.refine_hierarchy()
            assert False, "Expected ValueError"
        except ValueError as e:
            assert "No ontology available" in str(e)

    def test_extract_knowledge_structure(self):
        """验证知识抽取的结构完整性."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        assert isinstance(knowledge, ExtractedKnowledge)
        assert len(knowledge.entities) == 15
        assert len(knowledge.relations) == 14

    def test_extract_knowledge_entity_structure(self):
        """验证实体结构完整性."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        for entity in knowledge.entities:
            assert entity.name is not None
            assert entity.class_type is not None
            assert isinstance(entity.properties, dict)

    def test_extract_knowledge_relation_structure(self):
        """验证关系结构完整性."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        for relation in knowledge.relations:
            assert relation.source is not None
            assert relation.relation is not None
            assert relation.target is not None

    def test_extract_knowledge_entity_class_exists_in_ontology(self):
        """验证实体的类类型存在于本体中."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        class_names = {c.name for c in ontology.classes}
        
        for entity in knowledge.entities:
            assert entity.class_type in class_names, \
                f"Entity class '{entity.class_type}' not found in ontology"

    def test_extract_knowledge_specific_entities(self):
        """验证特定实体的提取."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        entity_names = {e.name for e in knowledge.entities}
        assert "阿里巴巴" in entity_names
        assert "马云" in entity_names
        assert "京东" in entity_names
        assert "淘宝" in entity_names

    def test_extract_knowledge_specific_relations(self):
        """验证特定关系的提取."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        relations = [(r.source, r.relation, r.target) for r in knowledge.relations]
        assert ("阿里巴巴", "FOUNDER", "马云") in relations
        assert ("阿里巴巴", "COMPETITOR", "京东") in relations
        assert ("京东", "FOUNDER", "刘强东") in relations

    def test_extract_knowledge_entity_data_properties(self):
        """验证实体的内在属性数据."""
        self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        alibaba = next(e for e in knowledge.entities if e.name == "阿里巴巴")
        assert alibaba.properties["FOUNDED_YEAR"] == 1999
        assert alibaba.properties["HEADQUARTERS"] == "杭州"
        
        amazon = next(e for e in knowledge.entities if e.name == "亚马逊")
        assert amazon.properties["FOUNDED_YEAR"] == 1994
        assert amazon.properties["HEADQUARTERS"] == "西雅图"

    def test_extract_knowledge_without_extract_ontology(self):
        """验证未提取本体时调用 extract_knowledge 抛出异常."""
        extractor = OntologyExtractor(self.llm)
        
        try:
            extractor.extract_knowledge("阿里巴巴由马云创立")
            assert False, "Expected ValueError"
        except ValueError as e:
            assert "No ontology available" in str(e)

    def test_full_pipeline(self):
        """验证完整的 OntoEKG 两阶段管线."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        assert len(ontology.classes) == 7
        
        refined = self.extractor.refine_hierarchy(ontology)
        assert refined is ontology
        
        assert any(c.name == "Organization" for c in ontology.classes)
        company_cls = next(c for c in ontology.classes if c.name == "Company")
        assert company_cls.parent == "Organization"

    def test_knowledge_extraction_uses_refined_ontology(self):
        """验证知识抽取使用精炼后的本体."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        self.extractor.refine_hierarchy(ontology)
        
        knowledge = self.extractor.extract_knowledge("阿里巴巴由马云创立")
        
        assert len(knowledge.entities) > 0
        assert len(knowledge.relations) > 0

    def test_ontology_has_both_intrinsic_and_relational_properties(self):
        """验证本体同时包含内在属性和关系属性（OntoKG 核心）."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        intrinsic_props = [p for p in ontology.properties if not p.is_relation]
        relational_props = [p for p in ontology.properties if p.is_relation]
        
        assert len(intrinsic_props) > 0, "Should have intrinsic properties"
        assert len(relational_props) > 0, "Should have relational properties"

    def test_intrinsic_properties_have_datatype_range(self):
        """验证内在属性的值域是数据类型（OntoKG）."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        intrinsic_props = [p for p in ontology.properties if not p.is_relation]
        
        for prop in intrinsic_props:
            assert prop.range in {"int", "string", "float", "bool"}, \
                f"Intrinsic property '{prop.name}' has non-datatype range: {prop.range}"

    def test_relational_properties_have_class_range(self):
        """验证关系属性的值域是类名（OntoKG）."""
        ontology = self.extractor.extract_ontology(["阿里巴巴由马云创立"])
        
        class_names = {c.name for c in ontology.classes}
        relational_props = [p for p in ontology.properties if p.is_relation]
        
        for prop in relational_props:
            assert prop.range in class_names or prop.range in {"Person", "Company", "Product"}, \
                f"Relational property '{prop.name}' has non-class range: {prop.range}"
