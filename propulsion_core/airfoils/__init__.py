"""Turbomachinery blade sections: generators, auto-designer and benchmark catalogue.

sections   parametric 2D sections (NACA 65, CDA, DCA, MCA, turbine cascade)
design     family selection and sizing per span station from Mach number and loading
catalogue  canonical rigs and cascades with design data, benchmarks and references
"""
from . import catalogue, design, sections
from .catalogue import (CATALOGUE, attach_coordinates, blade_table, cascade_profile, check_table, get,
                        instantiate_catalogue_stage, list_entries, load_coordinates, load_entry, reconstruct,
                        table_sections, table_stations)
from .design import RULES, SelectionRules, design_rows, section_for, select_family
from .sections import FAMILIES, camber_line, coordinates, edge_angles, half_thickness, loop, properties

__all__ = ["catalogue", "design", "sections", "CATALOGUE", "get", "list_entries", "load_coordinates",
           "reconstruct", "attach_coordinates", "blade_table", "cascade_profile", "check_table",
           "instantiate_catalogue_stage", "load_entry", "table_sections", "table_stations", "RULES", "SelectionRules", "design_rows", "section_for", "select_family",
           "FAMILIES", "camber_line", "coordinates", "edge_angles", "half_thickness", "loop", "properties"]
