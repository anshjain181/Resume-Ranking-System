from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_SKILL_HINTS = {
    "python", "sql", "java", "c++", "excel", "tableau", "power bi", "machine learning",
    "deep learning", "nlp", "bert", "transformers", "pytorch", "tensorflow", "fastapi",
    "streamlit", "docker", "aws", "gcp", "azure", "scikit-learn", "pandas", "numpy"
}



def main():
    parser = argparse.ArgumentParser(description="Build skill lexicon from Kaggle job or resume text")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--text_column", required=True)
    parser.add_argument("--output_json", default="./data/skill_lexicon.json")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    text = " ".join(df[args.text_column].dropna().astype(str).tolist()).lower()
    candidates = set(DEFAULT_SKILL_HINTS)
    for match in re.findall(r"\b[a-zA-Z][a-zA-Z\+\#\-\.]{2,}\b", text):
        if match in DEFAULT_SKILL_HINTS:
            candidates.add(match)

    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sorted(candidates), indent=2))
    print(f"Saved {len(candidates)} skills to {output}")


if __name__ == "__main__":
    main()
