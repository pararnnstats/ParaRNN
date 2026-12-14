import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

SETTINGS = {
    "ETTh1": [(48, 24), (96, 48), (168, 168), (336, 336)],
    "ETTh2": [(48, 24), (96, 48), (168, 168), (336, 336)],
    "ETTm1": [(48, 24), (96, 48), (288, 96), (672, 288)],
    "WTH": [(48, 24), (96, 48), (168, 168), (336, 336)],
}


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    result_dir = ROOT_DIR / "result"
    result_dir.mkdir(exist_ok=True)

    for dataset, settings in SETTINGS.items():
        for seq_len, pred_len in settings:
            log_path = result_dir / f"{dataset}_sl{seq_len}_pl{pred_len}.txt"
            print(f"Running {dataset}: seq_len={seq_len}, pred_len={pred_len}",
                  flush=True)

            with log_path.open("w") as log:
                subprocess.run(
                    [
                        sys.executable, "-u", str(ROOT_DIR / "exp.py"),
                        "--dataset", dataset,
                        "--seq_len", str(seq_len),
                        "--pred_len", str(pred_len),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print(f"Results saved to {log_path}", flush=True)


if __name__ == "__main__":
    main()
