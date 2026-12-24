from src.knowledge_graph.entity_resolver import EntityResolver
from src.knowledge_graph.query_entity_resolver import QueryEntityResolver
from src.storage.models import Entity, EntityAlias
from src.storage.repositories import EntityAliasRepository, EntityRepository


def create_entity(
    name="Graph Neural Network",
    normalized_name="graph neural network",
    entity_type="method",
):
    return Entity(
        canonical_name=name,
        normalized_name=normalized_name,
        entity_type=entity_type,
        description="Research entity.",
    )


def create_resolver(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity_resolver = EntityResolver(alias_repository)

    return QueryEntityResolver(
        entity_repository,
        alias_repository,
        entity_resolver,
    )


def test_resolves_canonical_entity_name(db_session):
    entity_repository = EntityRepository(db_session)
    entity = entity_repository.create(create_entity())

    resolver = create_resolver(db_session)

    result = resolver.resolve("How does Graph Neural Network work?")

    assert len(result.matches) == 1
    assert result.matches[0].entity.id == entity.id
    assert result.matches[0].match_type == "exact_name"
    assert result.entity_ids == [entity.id]


def test_resolves_entity_alias(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_entity())

    alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    resolver = create_resolver(db_session)
    result = resolver.resolve("Explain GNN architecture.")

    assert len(result.matches) == 1
    assert result.matches[0].entity.id == entity.id
    assert result.matches[0].match_type == "exact_alias"


def test_matching_is_case_insensitive(db_session):
    entity_repository = EntityRepository(db_session)
    entity = entity_repository.create(create_entity())

    resolver = create_resolver(db_session)

    result = resolver.resolve("GRAPH NEURAL NETWORK applications")

    assert len(result.matches) == 1
    assert result.matches[0].entity.id == entity.id


def test_does_not_match_partial_words(db_session):
    entity_repository = EntityRepository(db_session)

    entity_repository.create(
        create_entity(
            name="GNN",
            normalized_name="gnn",
        )
    )

    resolver = create_resolver(db_session)

    result = resolver.resolve("The beginning of the research.")

    assert result.matches == []
    assert result.entity_ids == []


def test_preserves_ambiguous_alias_matches(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    first_entity = entity_repository.create(create_entity())

    second_entity = entity_repository.create(
        create_entity(
            name="Another Graph Method",
            normalized_name="another graph method",
        )
    )

    for entity in (first_entity, second_entity):
        alias_repository.create(
            EntityAlias(
                entity_id=entity.id,
                alias="GNN",
                normalized_alias="gnn",
            )
        )

    resolver = create_resolver(db_session)
    result = resolver.resolve("Compare GNN approaches.")

    assert len(result.matches) == 2
    assert set(result.entity_ids) == {
        first_entity.id,
        second_entity.id,
    }


def test_does_not_return_duplicate_entity_ids(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_entity())

    alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    resolver = create_resolver(db_session)

    result = resolver.resolve("Compare Graph Neural Network with GNN.")

    assert len(result.entity_ids) == 1
    assert result.entity_ids[0] == entity.id


def test_empty_query_returns_no_matches(db_session):
    resolver = create_resolver(db_session)

    result = resolver.resolve("   ")

    assert result.matches == []
    assert result.entity_ids == []


def test_unrelated_query_returns_no_matches(db_session):
    entity_repository = EntityRepository(db_session)
    entity_repository.create(create_entity())

    resolver = create_resolver(db_session)

    result = resolver.resolve("Explain transformer architecture.")

    assert result.matches == []
