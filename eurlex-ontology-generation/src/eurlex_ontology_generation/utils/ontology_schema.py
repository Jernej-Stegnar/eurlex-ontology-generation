"""Pydantic schema for chunk-level ontologies, built from the controlled vocabulary.

Passed to Ollama as `format=<JSON schema>` so the model can only emit the
allowed class types, upper classes, actions, constraint operands, operators and
relations (grammar-constrained decoding). The same model validates revisions.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, create_model

from .vocabulary import OTHER_ACTION, Vocabulary, load_vocabulary

PROVISIONS = ("article", "recital", "annex", "other")
KINDS = ("class", "individual")


def _lit(values) -> object:
    return Literal[tuple(values)]  # type: ignore[valid-type]


class ODRLAlignment(BaseModel):
    core_entities: list[str]
    extensions: list[str]


class LegalPattern(BaseModel):
    pattern_name: str
    description: str
    entities_involved: list[str]


class ExampleInstance(BaseModel):
    entity: str
    example_value: str = Field(description="Short value copied from the text.")
    source_context: str = Field(description="The sentence the value comes from, copied from the text.")


EO_KINDS = ("entry_into_force", "application", "end_of_validity", "addition", "replacement", "repeal", "deletion",
            "amendment", "overrides", "defeater", "derogates_from", "without_prejudice_to", "territorial", "personal",
            "material", "temporal", "circumvention")


RULE_QUOTE_MIN_WORDS = 6        # T19 3.1a: same floor as eo_statements quotes and report_nonfit


def _eo_statement_model(constructs: tuple[str, ...]) -> type[BaseModel]:
    return create_model(
        "EoStatement",
        construct=(_lit(constructs), Field(description="Which approved extension construct this is.")),
        kind=(_lit(EO_KINDS), Field(description="Kind within the construct (see the construct list).")),
        quote=(str, Field(description="The provision's words copied exactly from the current chunk (>= 6 words).")),
        applies_to=(str, Field("", description="'act', the action_label of a rule of this chunk, or the act named in the text.")),
        date=(str, Field("", description="YYYY-MM-DD when the text gives a calendar date, else ''.")),
        date_expression=(str, Field("", description="Words that fix the date when there is no calendar date.")),
        location=(str, Field("", description="Provision cited: amended location, derogated or protected provision.")),
    )


@lru_cache(maxsize=8)
def build_ontology_model(vocabulary_path: str | None = None, constructs: tuple[str, ...] = (),
                         rule_quote: bool = False) -> type[BaseModel]:
    """Return the OntologyExtraction model for the given vocabulary file.

    ``constructs`` (T16 P4): approved extension constructs to add. Statement constructs add a top-level
    ``eo_statements`` list; ``constraint_logic`` and ``parties`` add optional rule fields. Empty = the schema
    the pipeline and agent A2 use, unchanged.
    ``rule_quote`` (T19 lever 3.1a, off by default): every rule carries ``quote``, the provision's words copied
    verbatim from the chunk (>= RULE_QUOTE_MIN_WORDS words), so a later pass can check it against the text.
    """
    vocab: Vocabulary = load_vocabulary(vocabulary_path)
    statement_constructs = tuple(c for c in constructs if c not in ("constraint_logic", "parties"))

    OntologyClass = create_model(
        "OntologyClass",
        name=(str, Field(description="CamelCase or snake_case name, no spaces.")),
        type=(_lit(vocab.core_types), ...),
        is_a=(_lit(vocab.upper_names), Field(description="Upper-ontology parent.")),
        kind=(_lit(KINDS), Field(description="'individual' for one named thing (a country, an institution, a named fund); 'class' for a kind of thing.")),
        description=(str, ...),
    )
    Relationship = create_model(
        "Relationship",
        source=(str, ...),
        relation=(_lit(vocab.relation_names), ...),
        target=(str, ...),
        description=(str, ""),
    )
    Constraint = create_model(
        "Constraint",
        left_operand=(_lit(vocab.left_operand_names), ...),
        operator=(_lit(vocab.operators), ...),
        right_operand=(str, Field(description="Value copied from the text; dates as YYYY-MM-DD.")),
        unit=(str, ""),
    )
    rule_fields = dict(
        action=(_lit([*vocab.action_names, OTHER_ACTION]), Field(description="Canonical verb.")),
        action_label=(str, Field(description="The action as worded in the text, snake_case verb plus object.")),
        party=(str, Field(description="Class or individual name of the party that holds the permission, prohibition or duty (ODRL assignee).")),
        assigner=(str, Field("", description="Party that grants the permission or imposes the duty, if stated.")),
        asset=(str, Field("", description="Class or individual name the action applies to.")),
        action_object=(str, Field("", description="What the action applies to, copied word for word from the text with all its qualifiers (e.g. 'vehicles registered before 1 January 2010 with a maximum mass above 3.5 tonnes'); asset stays the short class name.")),
        provision=(_lit(PROVISIONS), Field("article", description="Where the rule is stated. Recitals are not binding.")),
        constraints=(list[Constraint], Field(default_factory=list)),
    )
    if "constraint_logic" in constructs:
        rule_fields["constraint_logic"] = (Literal["and", "or", "xone"], Field(
            "and", description="How the constraints combine: and = all, or = any one, xone = exactly one."))
    if "parties" in constructs:
        rule_fields["parties"] = (list[str], Field(
            default_factory=list, description="All parties that hold this duty jointly, when there are several."))
    if rule_quote:
        rule_fields["quote"] = (str, Field(description=(
            f"The words of the provision that state this rule, copied exactly from the current chunk "
            f"(at least {RULE_QUOTE_MIN_WORDS} words, one sentence or less).")))
    Rule = create_model("Rule", **rule_fields)
    RightsModel = create_model(
        "RightsModel",
        permissions=(list[Rule], Field(default_factory=list)),
        prohibitions=(list[Rule], Field(default_factory=list)),
        duties=(list[Rule], Field(default_factory=list)),
    )
    top = dict(
        ontology_name=(str, ...),
        description=(str, ...),
        odrl_alignment=(ODRLAlignment, ...),
        classes=(list[OntologyClass], ...),
        relationships=(list[Relationship], Field(default_factory=list)),
        rights_model=(RightsModel, ...),
        legal_patterns=(list[LegalPattern], Field(default_factory=list)),
        example_instances=(list[ExampleInstance], Field(default_factory=list)),
    )
    if statement_constructs:
        top["eo_statements"] = (list[_eo_statement_model(statement_constructs)], Field(default_factory=list))
    return create_model("OntologyExtraction", **top)


EXPECTED_TOP_LEVEL_KEYS = [
    "ontology_name", "description", "odrl_alignment", "classes", "relationships",
    "rights_model", "legal_patterns", "example_instances",
]
RULE_KINDS = ("permissions", "prohibitions", "duties")
