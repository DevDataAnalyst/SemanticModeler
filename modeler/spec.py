"""
The editable model: what the user sees in the grid and what the Ossie writer and the flag rules read.
Built from the profile, then changed by the user (and, if asked, by AI suggestions).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import naming
from .profile import Dataset, Relationship


@dataclass
class FieldSpec:
    idx: int
    name: str
    datatype: str
    role: str
    description: str = ""
    synonyms: list = field(default_factory=list)
    include: bool = True
    source: str = "profile"          # who set name/description last: profile | dictionary | ai | user
    ai_name: str = ""                # pending AI suggestion
    ai_description: str = ""


@dataclass
class DatasetSpec:
    profile: Dataset
    name: str
    description: str = ""
    fields: list[FieldSpec] = field(default_factory=list)
    primary_key: list[int] = field(default_factory=list)
    include: bool = True
    ai_description: str = ""

    def field_by_idx(self, idx: int) -> FieldSpec:
        return next(f for f in self.fields if f.idx == idx)


@dataclass
class RelSpec:
    rel: Relationship
    include: bool = True


@dataclass
class ModelSpec:
    name: str
    description: str = ""
    source_prefix: str = "uploads"
    datasets: list[DatasetSpec] = field(default_factory=list)
    relationships: list[RelSpec] = field(default_factory=list)
    row_count_metrics: bool = True
    sum_metrics: bool = True

    def dataset(self, name: str) -> DatasetSpec | None:
        return next((d for d in self.datasets if d.profile.name == name), None)


def unique_dataset_names(datasets: list[Dataset]) -> list[Dataset]:
    """Give every dataset a unique name. Call before find_relationships, which refers to datasets by name."""
    for d, n in zip(datasets, naming.unique([d.name for d in datasets])):
        d.name = n
    return datasets


def from_profiles(datasets: list[Dataset], rels: list[Relationship], name: str | None = None) -> ModelSpec:
    names = [d.name for d in datasets]
    if len(set(names)) != len(names):
        raise ValueError("dataset names repeat; call unique_dataset_names() before find_relationships()")
    specs = []
    for d, n in zip(datasets, names):
        specs.append(DatasetSpec(
            profile=d, name=n, primary_key=list(d.primary_key),
            fields=[FieldSpec(idx=c.idx, name=c.field, datatype=c.datatype, role=c.role) for c in d.columns]))
    fk_cols = {(r.from_ds, i) for r in rels for i in r.from_cols}
    for d in specs:
        for f in d.fields:
            if f.role == "key" and f.idx not in d.primary_key and (d.name, f.idx) not in fk_cols:
                f.role = "attribute"     # code-like column that joins nothing in this upload
    model = name or (names[0] if len(names) == 1 else "uploaded_model")
    return ModelSpec(name=naming.snake(model, "model"), datasets=specs, relationships=[RelSpec(r) for r in rels])


def apply_dictionary_names(model: ModelSpec) -> int:
    """Use the abbreviation dictionary's expansion as the field name where one exists. Returns the count."""
    n = 0
    for d in model.datasets:
        taken = {f.name.lower() for f in d.fields}
        for f in d.fields:
            exp = d.profile.columns[f.idx].expansion
            if exp and f.source == "profile" and exp.lower() not in taken:
                taken.discard(f.name.lower())
                f.name, f.source = exp, "dictionary"
                taken.add(exp.lower())
                n += 1
    return n
