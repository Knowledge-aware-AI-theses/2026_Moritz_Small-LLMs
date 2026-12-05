from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class EntityState:
    query_entity: str #this is technically the ID

    depth: int

    facts: str # this is just a raw string containing a list of bullet points

    children: list[str] #these are the query entities of things found in facts

    parent_entity: str #this is from the query entity which mentioned this entity in its facts - we keep track of this for the sake of metadata and potential backtracking

    sentences: List[str] = field(default_factory=list)  #parsed facts

    metadata: dict = field(default_factory=dict) # might be useful in the future

    triples: List[Dict[str, Any]] = field(default_factory=list) #this is to store tuples, e.g. triples

    # Expected format: [{"entity": "Paris", "sentence_index": 2}]
    # We added this field for backwards compatibility
    child_contexts: List[Dict[str, Any]] = field(default_factory=list)