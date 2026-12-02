"""Launcher: installs the argpartition clamp (pgm_shim.py), then runs the authors' unmodified
extract_explanations.main() with the given CLI arguments."""
import sys, runpy
from pgm_shim import install_clamp
install_clamp()
sys.argv = ["extract_explanations.py"] + sys.argv[1:]
import extract_explanations
extract_explanations.main()
