import os
import sys

# The modules in src/ import each other by name (as run.py arranges): make them importable in tests too.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
