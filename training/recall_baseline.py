"""Run from the root of the unpacked training snapshot with python -m training.recall_baseline."""
import json
from pathlib import Path

from src.tasks import generate_mqar, generate_overwrite, generate_selective_copying


def main():
    conf = json.loads(Path("configs/tasks.json").read_text())
    for name, generator in (("mqar", generate_mqar), ("overwrite", generate_overwrite),
                            ("selective_copying", generate_selective_copying)):
        config = conf[name]
        inputs, labels = generator(**config, num_examples=1280, seed=102)
        if name == "mqar":
            index = 2 * config["num_kv_pairs"] - 1
        elif name == "overwrite":
            index = -2  # last value before the query
        else:
            index = -config["num_tokens_to_copy"] - 2  # last token before the marker
        mask = labels != -100
        correct = ((inputs[:, index, None] == labels) & mask).sum().item()
        targets = mask.sum().item()
        print(name, correct, targets, correct / targets)


if __name__ == "__main__":
    main()
