"""Download RecipeNLG from Hugging Face into data/raw/.

    uv run python scripts/download_dataset.py
"""

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "Mahimas/recipenlg"
TARGET = Path("data/raw")


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    data_files = [f for f in files if f.endswith((".csv", ".parquet"))]
    if not data_files:
        raise SystemExit(f"No data files found in {REPO_ID}: {files}")
    for name in data_files:
        print(f"Downloading {name} ...")
        path = hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=TARGET)
        print(f"  -> {path}")
    print("Set RAW_DATA_PATH in .env to the downloaded file.")


if __name__ == "__main__":
    main()
