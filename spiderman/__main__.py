"""python -m spiderman film | look | stills | video | cutout"""
import sys

STEPS = {"film": "film", "cutout": "cutout", "look": "edit", "stills": "edit", "video": "edit"}


def main(args):
    if not args or args[0] not in STEPS:
        raise SystemExit(f"Usage: {__doc__}   (add --help after a step to see its options)")
    if STEPS[args[0]] == "film":
        from .film import main as run
        return run(args[1:])
    if STEPS[args[0]] == "cutout":
        from .cutout import main as run
        return run()
    from .edit import main as run
    return run(args)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        pass
