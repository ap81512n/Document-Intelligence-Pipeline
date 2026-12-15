import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from document_intelligence.datasets.annotation_mapper import (
    ContractRecord,
    build_field_registry,
    map_contracts,
)
from document_intelligence.datasets.cuad_loader import CuadLoader
from document_intelligence.datasets.splitter import (
    assert_no_leakage,
    split_development,
)


def file_sha256(path: Path) -> str:

    with path.open("rb") as stream:
        return hashlib.file_digest(
            stream,
            "sha256",
        ).hexdigest()


def write_json(
    path: Path,
    payload: dict[str, object],
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def write_jsonl(
    path: Path,
    records: Iterable[dict[str, object]],
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(path)


def validate_categories(
    records: list[ContractRecord],
    expected_categories: set[str],
) -> None:

    for record in records:
        actual_categories = set(record.fields)

        missing = expected_categories - actual_categories

        unexpected = actual_categories - expected_categories

        if missing or unexpected:
            raise ValueError(
                f"Invalid categories for {record.document_id}. "
                f"Missing: {sorted(missing)}. "
                f"Unexpected: {sorted(unexpected)}"
            )


def dataset_statistics(
    records: list[ContractRecord],
) -> dict[str, object]:

    category_counts: dict[str, int] = {}

    total_fields = 0
    positive_fields = 0
    negative_fields = 0

    evidence_spans = 0
    invalid_offsets = 0

    for record in records:
        for category, annotation in record.fields.items():
            total_fields += 1

            category_counts.setdefault(category, 0)

            if annotation.present:
                positive_fields += 1

                category_counts[category] += 1

            else:
                negative_fields += 1

            for span in annotation.spans:
                evidence_spans += 1

                if not span.offset_verified:
                    invalid_offsets += 1

    return {
        "documents": len(records),
        "total_fields": total_fields,
        "positive_fields": positive_fields,
        "negative_fields": negative_fields,
        "evidence_spans": evidence_spans,
        "invalid_offsets": invalid_offsets,
        "positive_fields_by_category": category_counts,
    }


def export_split(
    name: str,
    records: list[ContractRecord],
    output_dir: Path,
) -> dict[str, object]:

    inputs_path = output_dir / f"{name}_inputs.jsonl"

    gold_path = output_dir / f"{name}_gold.jsonl"

    write_jsonl(
        inputs_path,
        (
            {
                "document_id": record.document_id,
                "title": record.title,
                "text": record.text,
                "content_hash": record.content_hash,
            }
            for record in records
        ),
    )

    write_jsonl(
        gold_path,
        (
            {
                "document_id": record.document_id,
                "fields": {
                    name: annotation.model_dump(mode="json")
                    for name, annotation in record.fields.items()
                },
            }
            for record in records
        ),
    )

    return {
        **dataset_statistics(records),
        "inputs_sha256": file_sha256(inputs_path),
        "gold_sha256": file_sha256(gold_path),
    }


def prepare_dataset(
    archive_path: Path,
    output_dir: Path,
    registry_path: Path,
    seed: int = 42,
    validation_ratio: float = 0.20,
) -> None:

    loader = CuadLoader(archive_path)

    raw_train = loader.load_train()

    raw_test = loader.load_test()

    registry = build_field_registry(raw_train)

    if len(registry) != 41:
        raise ValueError(f"Expected 41 CUAD categories, found {len(registry)}")

    train_records = map_contracts(raw_train)

    test_records = map_contracts(raw_test)

    expected_categories = set(registry)

    validate_categories(train_records, expected_categories)

    validate_categories(test_records, expected_categories)

    assert_no_leakage(train_records, test_records)

    development, validation = split_development(
        train_records,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    assert_no_leakage(development, test_records)

    assert_no_leakage(validation, test_records)

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.json"

    # Invalidate the old manifest before publishing new outputs.
    manifest_path.unlink(missing_ok=True)

    write_json(
        registry_path,
        {
            "dataset": "CUAD",
            "version": "v1",
            "category_count": len(registry),
            "fields": registry,
        },
    )

    development_stats = export_split(
        "development",
        development,
        output_dir,
    )

    validation_stats = export_split(
        "validation",
        validation,
        output_dir,
    )

    test_stats = export_split(
        "test",
        test_records,
        output_dir,
    )

    manifest: dict[str, object] = {
        "dataset": "CUAD",
        "version": "v1",
        "license": "CC BY 4.0",
        "preparation_version": "1.0",
        "archive_sha256": file_sha256(archive_path),
        "registry_sha256": file_sha256(registry_path),
        "seed": seed,
        "validation_ratio": validation_ratio,
        "official_test_split_preserved": True,
        "category_count": len(registry),
        "total_documents": (len(development) + len(validation) + len(test_records)),
        "splits": {
            "development": development_stats,
            "validation": validation_stats,
            "test": test_stats,
        },
    }

    write_json(manifest_path, manifest)

    print("CUAD dataset preparation completed")

    print(f"Categories: {len(registry)}")

    print(f"Development documents: {len(development)}")

    print(f"Validation documents: {len(validation)}")

    print(f"Test documents: {len(test_records)}")

    print(f"Output directory: {output_dir}")

    print(f"Field registry: {registry_path}")

    print(f"Manifest: {manifest_path}")


def main() -> None:

    parser = argparse.ArgumentParser(description="Prepare the CUAD benchmark dataset")

    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/cuad/raw/data.zip"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cuad/processed"),
    )

    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/cuad_fields.json"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.20,
    )

    args = parser.parse_args()

    prepare_dataset(
        archive_path=args.archive,
        output_dir=args.output,
        registry_path=args.registry,
        seed=args.seed,
        validation_ratio=args.validation_ratio,
    )


if __name__ == "__main__":
    main()
