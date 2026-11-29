"""生成、训练、评测和重放实验的命令行。"""

import argparse
from pathlib import Path

from .io import REVISION, ROOT, provenance, read, write


def main():
    parser = argparse.ArgumentParser(prog="python -m vrp2")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent / "models" / f"qwen-{REVISION}")
    parser.add_argument("--device", default="cuda")
    commands = parser.add_subparsers(required=True, dest="command")
    generate = commands.add_parser("generate")
    generate.add_argument("--jobs", type=int, default=4)
    commands.add_parser("train")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["test", "protected"], default="test")
    replay = commands.add_parser("replay")
    replay.add_argument("--group")
    replay.add_argument("--seed", type=int)
    verify = commands.add_parser("validate")
    verify.add_argument("--model", action="store_true")
    commands.add_parser("diagnose")
    commands.add_parser("report")
    args = parser.parse_args()
    cfg, run = read(args.config), args.run.resolve()
    saved = run / "config.json"
    if saved.exists() and read(saved) != cfg:
        raise ValueError("run already exists with different config")
    write(saved, cfg)

    if args.command == "generate":
        from .sampling import collect
        from .scenes import generate as generate_data

        write(run / "generation-source.json", provenance())
        generate_data(run, cfg)
        collect(run, cfg, "initial", "heuristic-mixture-v1", jobs=args.jobs)
    elif args.command == "train":
        from .training import train

        train(run, cfg, args.model_dir, args.device)
    elif args.command == "validate":
        from .verify import validate

        validate(run, cfg, args.model_dir if args.model else None, args.device)
    elif args.command == "report":
        from .report import report

        report(run, cfg)
    else:
        from .evaluation import diagnose, evaluate, replay

        common = (run, cfg, args.model_dir, args.device)
        if args.command == "evaluate":
            evaluate(*common, split=args.split)
        elif args.command == "replay":
            replay(*common, group=args.group, seed=args.seed)
        else:
            diagnose(*common)


if __name__ == "__main__":
    main()
