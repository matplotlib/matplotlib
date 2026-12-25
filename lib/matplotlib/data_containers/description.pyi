from dataclasses import dataclass
from typing import TypeAlias, overload

ShapeSpec: TypeAlias = tuple[str | int, ...]

@dataclass(frozen=True)
class Desc:
    shape: ShapeSpec
    coordinates: str = ...
    @staticmethod
    def validate_shapes(specification: dict[str, ShapeSpec | Desc], actual: dict[str, ShapeSpec | Desc], *, broadcast: bool = False) -> None: ...
    @staticmethod
    def compatible(a: dict[str, 'Desc'], b: dict[str, 'Desc'], aliases: tuple[tuple[str, str], ...] = ()) -> bool: ...

@overload
def desc_like(desc: Desc, shape: ShapeSpec | None = None, coordinates: str | None = None) -> Desc: ...
@overload
def desc_like(desc: dict[str, Desc], shape: ShapeSpec | None = None, coordinates: str | None = None) -> dict[str, Desc]: ...
