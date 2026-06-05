import argparse
import shutil
from pathlib import Path


HYBRID_SOURCE_BY_PANEL = {
    "MASTER": "v3",
    "PAH": "v3",
    "KANSER": "v2",
    "CFTR": "v2",
}


def detect_panel(filename: str):
    upper = filename.upper()
    for panel in HYBRID_SOURCE_BY_PANEL:
        if panel in upper:
            return panel
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-dir", required=True)
    parser.add_argument("--v3-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    v2_dir = Path(args.v2_dir)
    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied = []

    for panel, source in HYBRID_SOURCE_BY_PANEL.items():
        source_dir = v2_dir if source == "v2" else v3_dir

        matches = [
            p for p in source_dir.glob("*.csv")
            if detect_panel(p.name) == panel
        ]

        if not matches:
            raise FileNotFoundError(
                f"{panel} için {source_dir} içinde prediction CSV bulunamadı."
            )

        src = matches[0]
        dst = out_dir / src.name
        shutil.copy2(src, dst)

        copied.append({
            "panel": panel,
            "source": source,
            "from": str(src),
            "to": str(dst),
        })

    print("\nHibrit prediction dosyaları oluşturuldu:\n")
    for row in copied:
        print(
            f"{row['panel']}: {row['source']} -> "
            f"{row['to']}"
        )


if __name__ == "__main__":
    main()