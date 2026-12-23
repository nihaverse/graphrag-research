import uuid
from unittest.mock import Mock

import networkx as nx

from src.knowledge_graph import (
    EntityMergeService,
    EntityResolver,
    GraphBuilder,
    KnowledgeGraphPipeline,
)
from src.storage.models import Chunk, Entity, EntityAlias, EntityMention, Paper
from src.storage.repositories import (
    ChunkRepository,
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)


def create_chunk(db_session, text="Graph neural networks use deep learning."):
    paper = Paper(
        title="Pipeline Test Paper",
        authors=["Test Author"],
        abstract="Test abstract",
        publication_year=2025,
        file_path="data/papers/pipeline_test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=1,
    )
    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text=text,
        page_number=1,
        page_end=1,
        token_count=len(text.split()),
        content_hash=uuid.uuid4().hex,
    )
    db_session.add(chunk)
    db_session.flush()

    return paper, chunk


def create_entity(db_session, name, entity_type="method"):
    entity = Entity(
        canonical_name=name,
        normalized_name=" ".join(name.casefold().split()),
        entity_type=entity_type,
        description=f"Description of {name}",
    )
    db_session.add(entity)
    db_session.flush()
    return entity


def create_mention(db_session, entity, chunk, surface_form):
    mention = EntityMention(
        entity_id=entity.id,
        chunk_id=chunk.id,
        surface_form=surface_form,
        confidence=0.95,
    )
    db_session.add(mention)
    db_session.flush()
    return mention


def create_pipeline(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)
    mention_repository = EntityMentionRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)
    evidence_repository = RelationshipEvidenceRepository(db_session)

    entity_extractor = Mock()
    relationship_extractor = Mock()

    entity_resolver = EntityResolver(alias_repository)

    merge_service = EntityMergeService(
        session=db_session,
        entity_repository=entity_repository,
        alias_repository=alias_repository,
        mention_repository=mention_repository,
        relationship_repository=relationship_repository,
        evidence_repository=evidence_repository,
    )

    graph_builder = GraphBuilder(
        entity_repository=entity_repository,
        relationship_repository=relationship_repository,
    )

    pipeline = KnowledgeGraphPipeline(
        session=db_session,
        chunk_repository=ChunkRepository(db_session),
        entity_repository=entity_repository,
        alias_repository=alias_repository,
        mention_repository=mention_repository,
        entity_extractor=entity_extractor,
        relationship_extractor=relationship_extractor,
        entity_resolver=entity_resolver,
        entity_merge_service=merge_service,
        graph_builder=graph_builder,
    )

    return pipeline, entity_extractor, relationship_extractor


def test_empty_paper_returns_empty_graph(db_session):
    paper, _ = create_chunk(db_session)

    pipeline, entity_extractor, relationship_extractor = create_pipeline(db_session)

    # Remove the paper's chunk to simulate a paper without chunks.
    db_session.query(Chunk).filter(Chunk.paper_id == paper.id).delete()

    result = pipeline.process_paper(paper.id)

    assert result.paper_id == paper.id
    assert result.processed_chunks == 0
    assert result.extracted_entities == 0
    assert result.extracted_relationships == 0
    assert result.merged_entities == 0
    assert isinstance(result.graph, nx.MultiDiGraph)
    assert result.graph.number_of_nodes() == 0

    entity_extractor.extract_from_chunk.assert_not_called()
    relationship_extractor.extract_from_chunk.assert_not_called()


def test_pipeline_processes_chunks_and_builds_graph(db_session):
    paper, chunk = create_chunk(db_session)

    entity = create_entity(db_session, "Graph Neural Network")
    create_mention(db_session, entity, chunk, "GNN")

    pipeline, entity_extractor, relationship_extractor = create_pipeline(db_session)

    entity_extractor.extract_from_chunk.return_value = [entity]
    relationship_extractor.extract_from_chunk.return_value = []

    result = pipeline.process_paper(paper.id)

    entity_extractor.extract_from_chunk.assert_called_once_with(
        chunk_id=chunk.id,
        chunk_text=chunk.text,
    )
    relationship_extractor.extract_from_chunk.assert_called_once_with(
        chunk_id=chunk.id,
        chunk_text=chunk.text,
    )

    assert result.processed_chunks == 1
    assert result.extracted_entities == 1
    assert result.extracted_relationships == 0
    assert result.created_aliases == 1
    assert result.merged_entities == 0

    assert entity.id in result.graph
    assert result.graph.nodes[entity.id]["canonical_name"] == ("Graph Neural Network")


def test_pipeline_merges_entity_with_exact_alias_match(db_session):
    paper, chunk = create_chunk(db_session, "GNN is an effective method.")

    survivor = create_entity(db_session, "Graph Neural Network")
    duplicate = create_entity(db_session, "GNN")

    db_session.add(
        EntityAlias(
            entity_id=survivor.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )
    db_session.flush()

    create_mention(db_session, duplicate, chunk, "GNN")

    pipeline, entity_extractor, relationship_extractor = create_pipeline(db_session)

    entity_extractor.extract_from_chunk.return_value = [duplicate]
    relationship_extractor.extract_from_chunk.return_value = []

    result = pipeline.process_paper(paper.id)

    assert result.merged_entities == 1
    assert result.extracted_entities == 1

    assert EntityRepository(db_session).get_by_id(duplicate.id) is None
    assert EntityRepository(db_session).get_by_id(survivor.id) is not None

    # The duplicate's canonical name must survive as an alias.
    aliases = EntityAliasRepository(db_session).get_by_entity(survivor.id)

    assert "gnn" in [alias.normalized_alias for alias in aliases]

    assert survivor.id in result.graph
    assert duplicate.id not in result.graph


def test_pipeline_does_not_merge_fuzzy_matches(db_session):
    paper, chunk = create_chunk(db_session)

    existing = create_entity(db_session, "Graph Neural Network")
    extracted = create_entity(db_session, "Graph Neural Networks")

    create_mention(db_session, extracted, chunk, "Graph Neural Networks")

    pipeline, entity_extractor, relationship_extractor = create_pipeline(db_session)

    entity_extractor.extract_from_chunk.return_value = [extracted]
    relationship_extractor.extract_from_chunk.return_value = []

    result = pipeline.process_paper(paper.id)

    assert result.merged_entities == 0
    assert result.fuzzy_candidates >= 1

    assert EntityRepository(db_session).get_by_id(existing.id) is not None
    assert EntityRepository(db_session).get_by_id(extracted.id) is not None


def test_pipeline_does_not_merge_ambiguous_exact_aliases(db_session):
    paper, chunk = create_chunk(db_session)

    first = create_entity(db_session, "Graph Neural Network")
    second = create_entity(db_session, "General Neural Network")
    duplicate = create_entity(db_session, "GNN")

    db_session.add_all(
        [
            EntityAlias(
                entity_id=first.id,
                alias="GNN",
                normalized_alias="gnn",
            ),
            EntityAlias(
                entity_id=second.id,
                alias="GNN",
                normalized_alias="gnn",
            ),
        ]
    )
    db_session.flush()

    create_mention(db_session, duplicate, chunk, "GNN")

    pipeline, entity_extractor, relationship_extractor = create_pipeline(db_session)

    entity_extractor.extract_from_chunk.return_value = [duplicate]
    relationship_extractor.extract_from_chunk.return_value = []

    result = pipeline.process_paper(paper.id)

    assert result.merged_entities == 0
    assert result.ambiguous_entities == 1

    assert EntityRepository(db_session).get_by_id(first.id) is not None
    assert EntityRepository(db_session).get_by_id(second.id) is not None
    assert EntityRepository(db_session).get_by_id(duplicate.id) is not None
