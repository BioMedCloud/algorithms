"""Download the two open TotalSegmentator models. Used while building the image, never while running it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from segment import HOME, weight_hashes  # noqa: E402

EXPECTED = Path(__file__).resolve().parent.parent / "weights.sha256"

if __name__ == "__main__":
    from totalsegmentator.libs import download_pretrained_weights
    HOME.mkdir(parents=True, exist_ok=True)
    for task_id in (291, 298):
        download_pretrained_weights(task_id)
    found = "".join(f"{h}  {name}\n" for name, h in weight_hashes().items())
    if not EXPECTED.exists():
        EXPECTED.write_text(found, encoding="utf-8", newline="\n")
        print(f"Recorded the checksums in {EXPECTED}")
    elif EXPECTED.read_text(encoding="utf-8") != found:
        sys.exit(f"The weights differ from {EXPECTED}:\n{found}")
    else:
        print("The weights match the recorded checksums.")
