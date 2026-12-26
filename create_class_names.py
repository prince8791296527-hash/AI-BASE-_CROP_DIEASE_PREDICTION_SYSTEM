import json
from backend.config import DATASET_PATH, CLASS_NAMES_PATH

if not DATASET_PATH.is_dir():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}\n"
        "Place the PlantVillage class folders in the expected dataset directory."
    )

# flow_from_directory uses alphabetical class-folder order by default.
class_names = sorted(p.name for p in DATASET_PATH.iterdir() if p.is_dir())
if not class_names:
    raise RuntimeError("No class folders were found in the dataset directory.")

CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=2)
print(f"Saved {len(class_names)} class names to: {CLASS_NAMES_PATH}")
for index, name in enumerate(class_names):
    print(index, name)
