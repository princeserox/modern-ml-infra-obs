from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
MODEL_SRC_DIR = ROOT / "models" / "iris" / "src"
for path in [str(SRC_DIR), str(MODEL_SRC_DIR)]:
    if path not in sys.path:
        sys.path.insert(0, path)

from ml_pipeline.training.run import train


if __name__ == "__main__":
    print(train())
