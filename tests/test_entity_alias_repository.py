
import pytest
from sqlalchemy.exc import IntegrityError

from src.storage.models import Entity, EntityAlias
from src.storage.repositories import EntityAliasRepository, EntityRepository


def create_test_entity(
    canonical_name="Graph Neural Network",
    normalized_name="graph neural network",
    entity_type="method",
):
    return Entity(
        canonical_name=canonical_name,
        normalized_name=normalized_name,
        entity_type=entity_type,
        description="A graph-based neural network method.",
    )


def test_create_and_get_alias(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    alias = alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    result = alias_repository.get_by_id(alias.id)

    assert result is not None
    assert result.alias == "GNN"
    assert result.entity_id == entity.id


def test_get_aliases_by_normalized_alias(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    alias = alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    result = alias_repository.get_by_normalized_alias("gnn")

    assert len(result) == 1
    assert result[0].id == alias.id


def test_get_aliases_by_entity(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    first_alias = alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )
    second_alias = alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="Graph Network",
            normalized_alias="graph network",
        )
    )

    result = alias_repository.get_by_entity(entity.id)

    assert len(result) == 2
    assert {item.id for item in result} == {
        first_alias.id,
        second_alias.id,
    }


def test_get_by_entity_and_normalized_alias(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    alias = alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    result = alias_repository.get_by_entity_and_normalized_alias(
        entity.id,
        "gnn",
    )

    assert result is not None
    assert result.id == alias.id


def test_same_alias_allowed_for_different_entities(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    first_entity = entity_repository.create(create_test_entity())
    second_entity = entity_repository.create(
        create_test_entity(
            canonical_name="Another Graph Method",
            normalized_name="another graph method",
        )
    )

    first_alias = alias_repository.create(
        EntityAlias(
            entity_id=first_entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )
    second_alias = alias_repository.create(
        EntityAlias(
            entity_id=second_entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    result = alias_repository.get_by_normalized_alias("gnn")

    assert len(result) == 2
    assert {item.id for item in result} == {
        first_alias.id,
        second_alias.id,
    }


def test_duplicate_alias_for_same_entity_rejected(db_session):
    entity_repository = EntityRepository(db_session)
    alias_repository = EntityAliasRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    alias_repository.create(
        EntityAlias(
            entity_id=entity.id,
            alias="GNN",
            normalized_alias="gnn",
        )
    )

    with pytest.raises(IntegrityError):
        alias_repository.create(
            EntityAlias(
                entity_id=entity.id,
                alias="Graph Neural Network Short Name",
                normalized_alias="gnn",
            )
        )

    db_session.rollback()
