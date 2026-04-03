"""
Trading Signal Agent — entry point.
Launch with:  streamlit run main.py
"""

import sys
import os

# Ensure project root is on the path so relative imports work
sys.path.insert(0, os.path.dirname(__file__))

from ui.dashboard import render

if __name__ == "__main__":
    render()
else:
    # Streamlit executes at module level
    render()
