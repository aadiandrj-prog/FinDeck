"""Root Streamlit entry point.

Run with:
    python3 -m streamlit run app.py
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qrpie.streamlit_app import main


if __name__ == "__main__":
    main()
