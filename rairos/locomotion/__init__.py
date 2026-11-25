"""Locomotion: kinematics, static & dynamic gaits, and the Walker module."""
from .gait import (DYNAMIC_GAITS, STATIC_GAITS, DynamicGait, Gait, HopfCPG, StaticGait,
                   available_gaits, make_gait, swing_profile)
from .kinematics import Body, Leg, UnreachableError, convex_hull, stability_margin
from .walker import Walker

__all__ = ["Body", "Leg", "UnreachableError", "convex_hull", "stability_margin",
           "Gait", "StaticGait", "DynamicGait", "HopfCPG", "make_gait", "available_gaits",
           "swing_profile", "STATIC_GAITS", "DYNAMIC_GAITS", "Walker"]
