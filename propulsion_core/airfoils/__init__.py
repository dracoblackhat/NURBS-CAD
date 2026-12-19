"""Turbomachinery blade sections: generators, auto-designer and benchmark catalogue.

sections   parametric 2D sections (NACA 65, CDA, DCA, MCA, turbine cascade)
design     family selection and sizing per span station from Mach number and loading
catalogue  canonical rigs and cascades with design data, benchmarks and references
"""
from . import catalogue, design, sections
from .catalogue import CATALOGUE, get, list_entries, load_coordinates, reconstruct
from .design import RULES, SelectionRules, design_rows, section_for, select_family
from .sections import FAMILIES, camber_line, coordinates, edge_angles, half_thickness, loop, properties

__all__ = ["catalogue", "design", "sections", "CATALOGUE", "get", "list_entries", "load_coordinates",
           "reconstruct", "RULES", "SelectionRules", "design_rows", "section_for", "select_family",
           "FAMILIES", "camber_line", "coordinates", "edge_angles", "half_thickness", "loop", "properties"]
