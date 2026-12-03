from pathlib import Path

# Anchor: always points to Capstone-project/
# Path(__file__) = .../Capstone-project/src/utils/paths.py
# parents[0] = utils/, parents[1] = src/, parents[2] = Capstone-project/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def resolve_path(relative_path: str) -> Path:
    """ 
        Converts a YAML relative path into as absolute path anchored at PROJECT_ROOT.   
    """
    return PROJECT_ROOT / relative_path