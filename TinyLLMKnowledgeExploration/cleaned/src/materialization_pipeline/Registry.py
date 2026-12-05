from typing import Dict, Callable
from ProcessingStep import ProcessingStep

class ProcessingStepRegistry:
    def __init__(self):
        self._registry: Dict[str, ProcessingStep] = {}

    def register(self, name: str):
        """Decorator to register a processing step function or class."""
        def decorator(func_or_class):
            self._registry[name] = func_or_class
            return func_or_class
        return decorator

    def get(self, name: str, default=None) -> ProcessingStep:
        return self._registry.get(name, default)

PROCESSING_REGISTRY = ProcessingStepRegistry()