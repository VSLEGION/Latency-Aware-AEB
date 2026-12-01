"""Make the repo root importable so tests can do `from src.braking import ...`.

pytest adds the rootdir (where this file lives) to sys.path, so `import src`
resolves regardless of the directory pytest is launched from.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
