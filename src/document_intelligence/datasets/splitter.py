import random
from collections import defaultdict

from document_intelligence.datasets.annotation_mapper import (
    ContractRecord,
)


def assert_no_leakage(
    first: list[ContractRecord],
    second: list[ContractRecord],
) -> None:
    """Reject duplicate identities or contents across splits."""

    first_ids = {record.document_id for record in first}

    second_ids = {record.document_id for record in second}

    first_hashes = {record.content_hash for record in first}

    second_hashes = {record.content_hash for record in second}

    if first_ids & second_ids:
        raise ValueError("Document identity leakage detected")

    if first_hashes & second_hashes:
        raise ValueError("Duplicate document content detected")


def split_development(
    records: list[ContractRecord],
    validation_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[ContractRecord], list[ContractRecord]]:
    """Create reproducible, content-grouped partitions."""

    if not 0 < validation_ratio < 1:
        raise ValueError("Invalid validation ratio")

    groups: dict[str, list[ContractRecord]] = defaultdict(list)

    for record in records:
        groups[record.content_hash].append(record)

    group_keys = sorted(groups)

    if len(group_keys) < 2:
        raise ValueError("At least two independent document groups required")

    rng = random.Random(seed)

    rng.shuffle(group_keys)

    target = max(
        1,
        round(len(records) * validation_ratio),
    )

    development: list[ContractRecord] = []
    validation: list[ContractRecord] = []

    for index, key in enumerate(group_keys):
        is_last_group = index == len(group_keys) - 1

        if len(validation) < target and not is_last_group:
            validation.extend(groups[key])

        else:
            development.extend(groups[key])

    assert_no_leakage(development, validation)

    return (
        sorted(development, key=lambda r: r.document_id),
        sorted(validation, key=lambda r: r.document_id),
    )
