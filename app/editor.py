"""Düğüm editörü için geri alınabilir belge komutları."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import Path


class Command:
    def apply(self) -> None: ...
    def undo(self) -> None: ...

@dataclass
class MoveNode(Command):
    path: Path
    index: int
    target: tuple[float, float]
    _before: np.ndarray | None = None
    def apply(self):
        self._before = self.path.points[self.index].copy()
        self.path.points[self.index] = self.target
        self.path.segments.clear()
    def undo(self):
        self.path.points[self.index] = self._before

@dataclass
class InsertNode(Command):
    path: Path
    index: int
    point: tuple[float, float]
    def apply(self):
        self.path.points = np.insert(self.path.points, self.index, self.point, axis=0)
        self.path.segments.clear()
    def undo(self):
        self.path.points = np.delete(self.path.points, self.index, axis=0)

@dataclass
class DeleteNode(Command):
    path: Path
    index: int
    _deleted: np.ndarray | None = None
    def apply(self):
        if self.path.closed and len(self.path.points) <= 3:
            raise ValueError("Kapalı yol üç düğümden daha aza indirilemez.")
        self._deleted = self.path.points[self.index].copy()
        self.path.points = np.delete(self.path.points, self.index, axis=0)
        self.path.segments.clear()
    def undo(self):
        self.path.points = np.insert(self.path.points, self.index, self._deleted, axis=0)

@dataclass
class CommandHistory:
    undo_stack: list[Command] = field(default_factory=list)
    redo_stack: list[Command] = field(default_factory=list)
    def execute(self, command: Command):
        command.apply()
        self.undo_stack.append(command)
        self.redo_stack.clear()
    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        command = self.undo_stack.pop()
        command.undo()
        self.redo_stack.append(command)
        return True
    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        command = self.redo_stack.pop()
        command.apply()
        self.undo_stack.append(command)
        return True
