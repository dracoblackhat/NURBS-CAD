"""Turbomachinery blade sections: generators, auto-designer and benchmark catalogue.

sections   parametric 2D sections (NACA 65, CDA, DCA, MCA, turbine cascade) used by the CAD loft
generators differentiable pure-JAX generators: closed upper/lower curves, round edges, exact gradients
design     family selection and sizing per span station from Mach number and loading
selector   design_engine_blading: auto and catalogue-seeded blading of the whole engine, guardrails
catalogue  canonical rigs and cascades with design data, benchmarks and references
"""
from . import catalogue, design, generators, sections, selector
from .catalogue import (CATALOGUE, attach_coordinates, blade_table, cascade_profile, check_table, get,
                        instantiate_catalogue_stage, list_entries, load_coordinates, load_entry, reconstruct,
                        table_sections, table_stations)
from .generators import (GENERATORS, CDAGenerator, DCAGenerator, MCAGenerator, NACA65Generator,
                         TurbineCascadeGenerator, lieblein)
from .selector import design_engine_blading, morph_seed
from .design import RULES, SelectionRules, design_rows, section_for, select_family
from .sections import FAMILIES, camber_line, coordinates, edge_angles, half_thickness, loop, properties

__all__ = ["catalogue", "design", "generators", "sections", "selector", "design_engine_blading", "morph_seed", "GENERATORS", "CDAGenerator", "DCAGenerator",
           "MCAGenerator", "NACA65Generator", "TurbineCascadeGenerator", "lieblein", "CATALOGUE", "get", "list_entries", "load_coordinates",
           "reconstruct", "attach_coordinates", "blade_table", "cascade_profile", "check_table",
           "instantiate_catalogue_stage", "load_entry", "table_sections", "table_stations", "RULES", "SelectionRules", "design_rows", "section_for", "select_family",
           "FAMILIES", "camber_line", "coordinates", "edge_angles", "half_thickness", "loop", "properties"]
