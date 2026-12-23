from src.knowledge_graph import EntityResolver
from src.storage.models import Entity, EntityAlias
from src.storage.repositories import EntityAliasRepository


def create_entity(
    name="Graph Neural Network",
    normalized_name="graph neural network",
    entity_type="method",
):
    return Entity(
        canonical_name=name,
        normalized_name=normalized_name,
        entity_type=entity_type,
        description="Graph-based method.",
    )


def test_exact_canonical_name_match(db_session):
    entity = create_entity()
    resolver = EntityResolver(EntityAliasRepository(db_session))

    result = resolver.find_candidates(
        "Graph Neural Network",
        "method",
        [entity],
    )

    assert len(result.matches) == 1
    assert result.matches[0].confidence == 1.0
    assert result.matches[0].match_type == "exact_name"
    assert result.auto_merge_candidate is entity


def test_exact_alias_match(db_session):
    entity = create_entity()
    db_session.add(entity)
    db_session.flush()

    alias_repository = EntityAliasRepository(db_session)
    alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    resolver = EntityResolver(alias_repository)

    result = resolver.find_candidates("GNN", "method", [entity])

    assert len(result.matches) == 1
    assert result.matches[0].confidence == 0.98
    assert result.matches[0].match_type == "exact_alias"
    assert result.auto_merge_candidate is entity


def test_fuzzy_name_match_is_not_auto_merged(db_session):
    entity = create_entity()
    resolver = EntityResolver(EntityAliasRepository(db_session))

    result = resolver.find_candidates(
        "Graph Neural Networks",
        "method",
        [entity],
    )

    assert len(result.matches) == 1
    assert result.matches[0].match_type == "fuzzy_name"
    assert result.matches[0].confidence >= resolver.FUZZY_THRESHOLD
    assert result.auto_merge_candidate is None


def test_different_entity_type_is_not_matched(db_session):
    entity = create_entity(entity_type="method")
    resolver = EntityResolver(EntityAliasRepository(db_session))

    result = resolver.find_candidates(
        "Graph Neural Network",
        "concept",
        [entity],
    )

    assert result.matches == []
    assert result.auto_merge_candidate is None


def test_ambiguous_alias_is_not_auto_merged(db_session):
    first_entity = create_entity()
    second_entity = create_entity(
        name="Another Graph Method",
        normalized_name="another graph method",
    )

    db_session.add_all([first_entity, second_entity])
    db_session.flush()

    alias_repository = EntityAliasRepository(db_session)

    for entity in (first_entity, second_entity):
        alias_repository.create(
            EntityAlias(
                entity_id=entity.id,
                alias="GNN",
                normalized_alias="gnn",
            )
        )

    resolver = EntityResolver(alias_repository)

    result = resolver.find_candidates(
        "GNN",
        "method",
        [first_entity, second_entity],
    )

    assert len(result.matches) == 2
    assert result.is_ambiguous is True
    assert result.auto_merge_candidate is None


def test_exact_match_takes_priority_over_fuzzy_match(db_session):
    exact_entity = create_entity()
    fuzzy_entity = create_entity(
        name="Graph Neural Networks",
        normalized_name="graph neural networks",
    )

    resolver = EntityResolver(EntityAliasRepository(db_session))

    result = resolver.find_candidates(
        "Graph Neural Network",
        "method",
        [exact_entity, fuzzy_entity],
    )

    assert len(result.matches) == 1
    assert result.matches[0].entity is exact_entity
    assert result.matches[0].match_type == "exact_name"
    assert result.matches[0].confidence == 1.0


def test_empty_name_returns_no_matches(db_session):
    resolver = EntityResolver(EntityAliasRepository(db_session))

    result = resolver.find_candidates("   ", "method", [])

    assert result.matches == []
    assert result.auto_merge_candidate is None
