"""2D engineering drawings that stay associated with the 3D model."""
from .drawing import SHEETS, Drawing, DrawingError
from .project import ORIENTATIONS, Frame, find_holes, hidden_line

__all__ = ["Drawing", "DrawingError", "SHEETS", "ORIENTATIONS", "Frame", "find_holes", "hidden_line"]
