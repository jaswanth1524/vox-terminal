# PyObjC builds this module's names at runtime from the macOS framework headers,
# so static analysis cannot enumerate them. Every symbol is typed as Any.
from typing import Any

def __getattr__(name: str) -> Any: ...
