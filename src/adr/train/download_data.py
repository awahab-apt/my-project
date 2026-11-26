"""Stage 0 — download the PlantVillage shards and record provenance."""
from __future__ import annotations

import argparse

from ..config import load_config
from ..data.sources import Provenance, fetch_plantvillage
from ..utils import get_logger, setup_logging, write_json

log = get_logger("adr.train.download")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage data")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(logfile=cfg.paths.logs / "download.log")

    provenance = Provenance(cfg.paths.artifacts / "provenance" / "downloads.json")
    files = fetch_plantvillage(cfg.paths.data_raw, provenance)
    summary = {
        "files": {k: str(v) for k, v in files.items()},
        "provenance": provenance.summary(),
    }
    write_json(cfg.paths.artifacts / "provenance" / "summary.json", summary)
    log.info("Download complete: %s", summary["provenance"])


if __name__ == "__main__":
    main()
