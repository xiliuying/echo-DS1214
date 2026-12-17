"""Generate NVIDIA RULER NIAH with its own generator, without the essay downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import yaml

TASK = "niah_multikey_2"
REV = "db43f92ff634bbce1c33d1fb15858aec4bba509a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    src = args.root.resolve() / "source" / f"RULER-{REV}" / "scripts"
    conf = yaml.safe_load((src / "synthetic.yaml").read_text())[TASK]
    constants = runpy.run_path(str(src / "data/synthetic/constants.py"))["TASKS"][conf["task"]]
    template = runpy.run_path(str(src / "data/template.py"))["Templates"]["base"]
    prompt = template.format(task_template=constants["template"]) + constants["answer_prefix"]
    for length in (4096, 16384, 32768):
        dest = args.root.resolve() / "ds1214-s42" / str(length)
        path = dest / TASK / "validation.jsonl"
        if path.exists():
            raise FileExistsError(path)
        cmd = [
            sys.executable, "data/synthetic/niah.py", "--save_dir", str(dest),
            "--save_name", TASK, "--subset", "validation", "--tokenizer_path",
            str(args.model.resolve()), "--tokenizer_type", "hf", "--max_seq_length", str(length),
            "--tokens_to_generate", str(constants["tokens_to_generate"]), "--num_samples", "4",
            "--random_seed", "42", "--template", prompt,
        ]
        for key, val in conf["args"].items():
            cmd.extend(["--" + key, str(val)])
        subprocess.run(cmd, cwd=src, check=True)
        print(path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
        items = list(map(json.loads, path.read_text().splitlines()))
        if len(items) != 4:
            raise ValueError("Incomplete dataset")
        for row in items:
            target, = row["outputs"]
            print(row["index"], row["length"], row.get("token_position_answer"), target,
                  row["input"].count(target), flush=True)
            if row["input"].count(target) != 1 or row["length"] > length:
                raise ValueError("Check target or length")


if __name__ == "__main__":
    main()
