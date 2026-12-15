"""pcgui: a Thermo-Calc-like graphical front end for pycalphad.

Layers (strict import direction):  core (no Qt)  <-  worker  <-  gui
New calculation types are added as activities (pcgui/activities/*.py) registered with @register_activity.
"""
__version__ = "0.1.0"
