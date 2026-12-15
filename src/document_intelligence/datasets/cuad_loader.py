from pathlib import Path
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field


class RawModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="ignore",
    )


class RawAnswer(RawModel):
    text: str = Field(min_length=1)
    answer_start: int = Field(ge=0)


class RawQuestion(RawModel):
    id: str
    question: str
    answers: list[RawAnswer]
    is_impossible: bool | None = None


class RawParagraph(RawModel):
    context: str
    qas: list[RawQuestion]


class RawContract(RawModel):
    title: str = Field(min_length=1)
    paragraphs: list[RawParagraph]


class RawDataset(RawModel):
    data: list[RawContract]


class CuadLoader:
    """Load and validate the official CUAD benchmark."""

    MAX_JSON_BYTES = 512 * 1024 * 1024

    def __init__(self, archive_path: Path) -> None:
        self.archive_path = archive_path

    def load(self, filename: str) -> list[RawContract]:

        if not self.archive_path.is_file():
            raise FileNotFoundError(self.archive_path)

        with ZipFile(self.archive_path) as archive:
            matches = [
                member
                for member in archive.infolist()
                if not member.is_dir() and Path(member.filename).name == filename
            ]

            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} in the archive")

            member = matches[0]

            if member.file_size > self.MAX_JSON_BYTES:
                raise ValueError("Dataset file exceeds size limit")

            with archive.open(member) as stream:
                content = stream.read(self.MAX_JSON_BYTES + 1)

            if len(content) > self.MAX_JSON_BYTES:
                raise ValueError("Dataset exceeds read limit")

        dataset = RawDataset.model_validate_json(content)

        if not dataset.data:
            raise ValueError("Dataset contains no contracts")

        return dataset.data

    def load_train(self) -> list[RawContract]:
        return self.load("train_separate_questions.json")

    def load_test(self) -> list[RawContract]:
        return self.load("test.json")
