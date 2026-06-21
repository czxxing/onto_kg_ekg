from .models import (
    OntologyClass, OntologyProperty, OntologySchema,
    EntityInstance, RelationInstance, ExtractedKnowledge
)
from .extractor import OntologyExtractor

__all__ = [
    "OntologyClass", "OntologyProperty", "OntologySchema",
    "EntityInstance", "RelationInstance", "ExtractedKnowledge",
    "OntologyExtractor"
]
