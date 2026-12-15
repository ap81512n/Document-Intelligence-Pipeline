import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from document_intelligence.datasets.annotation_mapper import (
    build_field_registry,
    extract_category,
    map_contracts,
)
from document_intelligence.datasets.cuad_loader import (
    CuadLoader,
    RawContract,
)
from document_intelligence.datasets.prepare_cuad import (
    export_split,
    validate_categories,
)
from document_intelligence.datasets.splitter import (
    assert_no_leakage,
    split_development,
)


def make_contract(
    title: str = "Contract A",
    text: str = "California law applies.",
    answer: str = "California",
    answer_start: int = 0,
) -> RawContract:

    return RawContract.model_validate(
        {
            "title": title,
            "paragraphs": [
                {
                    "context": text,
                    "qas": [
                        {
                            "id": f"{title}__Governing Law",
                            "question": ('Highlight the parts related to "Governing Law".'),
                            "answers": [
                                {
                                    "text": answer,
                                    "answer_start": answer_start,
                                }
                            ],
                            "is_impossible": False,
                        },
                        {
                            "id": f"{title}__Renewal Term",
                            "question": ('Highlight the parts related to "Renewal Term".'),
                            "answers": [],
                            "is_impossible": True,
                        },
                    ],
                }
            ],
        }
    )


def test_extract_category() -> None:

    question = 'Highlight the parts related to "Governing Law".'

    assert extract_category(question) == "Governing Law"


def test_invalid_question() -> None:

    with pytest.raises(ValueError):
        extract_category("Invalid question format")


def test_field_registry() -> None:

    registry = build_field_registry([make_contract()])

    assert set(registry) == {
        "Governing Law",
        "Renewal Term",
    }


def test_annotation_mapping() -> None:

    records = map_contracts([make_contract()])

    assert len(records) == 1

    annotation = records[0].fields["Governing Law"]

    assert annotation.present is True

    assert annotation.spans[0].text == "California"

    assert annotation.spans[0].start == 0

    assert annotation.spans[0].end == 10

    assert annotation.spans[0].offset_verified is True


def test_absent_annotation() -> None:

    records = map_contracts([make_contract()])

    annotation = records[0].fields["Renewal Term"]

    assert annotation.present is False

    assert annotation.spans == []


def test_invalid_evidence_offset() -> None:

    contract = make_contract(answer_start=5)

    records = map_contracts([contract])

    span = records[0].fields["Governing Law"].spans[0]

    assert span.offset_verified is False


def test_duplicate_annotations_are_merged() -> None:

    contract = make_contract()

    records = map_contracts([contract, contract])

    assert len(records) == 1

    assert len(records[0].fields["Governing Law"].spans) == 1


def test_document_identity_leakage() -> None:

    records = map_contracts([make_contract()])

    with pytest.raises(ValueError, match="identity leakage"):
        assert_no_leakage(records, records)


def test_duplicate_content_leakage() -> None:

    first = map_contracts(
        [
            make_contract(title="Contract A"),
        ]
    )

    second = map_contracts(
        [
            make_contract(title="Contract B"),
        ]
    )

    with pytest.raises(ValueError, match="Duplicate document"):
        assert_no_leakage(first, second)


def test_reproducible_dataset_split() -> None:

    contracts = [
        make_contract(
            title=f"Contract {index}",
            text=f"California law applies. Reference {index}.",
        )
        for index in range(10)
    ]

    records = map_contracts(contracts)

    first = split_development(records, seed=42)

    second = split_development(records, seed=42)

    assert first == second

    assert len(first[0]) == 8

    assert len(first[1]) == 2

    assert_no_leakage(first[0], first[1])


def test_duplicate_group_remains_together() -> None:

    records = map_contracts(
        [
            make_contract(title="Contract A"),
            make_contract(title="Contract B"),
            make_contract(
                title="Contract C",
                text="California law applies. Different terms.",
            ),
        ]
    )

    development, validation = split_development(
        records,
        seed=42,
    )

    assert len(development) + len(validation) == 3

    assert_no_leakage(development, validation)


def test_missing_category_validation() -> None:

    records = map_contracts([make_contract()])

    with pytest.raises(ValueError, match="Invalid categories"):
        validate_categories(
            records,
            {
                "Governing Law",
                "Renewal Term",
                "Parties",
            },
        )


def test_load_dataset_archive(tmp_path: Path) -> None:

    archive_path = tmp_path / "data.zip"

    payload = {
        "data": [make_contract().model_dump()],
    }

    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "train_separate_questions.json",
            json.dumps(payload),
        )

    loader = CuadLoader(archive_path)

    contracts = loader.load_train()

    assert len(contracts) == 1

    assert contracts[0].title == "Contract A"


def test_missing_dataset_file(tmp_path: Path) -> None:

    loader = CuadLoader(tmp_path / "missing.zip")

    with pytest.raises(FileNotFoundError):
        loader.load_train()


def test_invalid_annotation_type() -> None:

    with pytest.raises(ValidationError):
        RawContract.model_validate(
            {
                "title": "Invalid Contract",
                "paragraphs": [
                    {
                        "context": "California",
                        "qas": [
                            {
                                "id": "test",
                                "question": "Test",
                                "answers": [
                                    {
                                        "text": "California",
                                        "answer_start": "zero",
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        )


def test_export_separates_inputs_and_answers(
    tmp_path: Path,
) -> None:

    records = map_contracts([make_contract()])

    statistics = export_split(
        "development",
        records,
        tmp_path,
    )

    inputs = json.loads((tmp_path / "development_inputs.jsonl").read_text())

    gold = json.loads((tmp_path / "development_gold.jsonl").read_text())

    assert "fields" not in inputs

    assert "text" not in gold

    assert inputs["document_id"] == gold["document_id"]

    assert statistics["documents"] == 1

    assert statistics["positive_fields"] == 1

    assert statistics["negative_fields"] == 1
