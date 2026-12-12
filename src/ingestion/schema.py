
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Document:

    document_id: str
    text: str
    source_type: str
    source_path: str
    locator: str

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict:

        return asdict(self)
