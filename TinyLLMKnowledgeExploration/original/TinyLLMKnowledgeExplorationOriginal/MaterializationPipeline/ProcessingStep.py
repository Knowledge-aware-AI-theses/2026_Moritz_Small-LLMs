from typing import Protocol
from typing import List
from EntityState import EntityState
from PipelineWorker import PipelineWorker

from typing import Protocol, List
from EntityState import EntityState

class ProcessingStep(Protocol):
    def __call__(self, entities: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
        #actually we need to input a list to be able to do batching
        raise NotImplementedError