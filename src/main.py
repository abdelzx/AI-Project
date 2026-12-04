"""Entry point of the tournament scheduling tool.

    python main.py                 start the graphical user interface
    python main.py <command> ...   use the command line (see --help)

Commands currently wired:
    generate    create a random instance file
    show        print the summary of an instance file
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from instance import InstanceError, generate_instance, load_instance, save_instance


def cmd_generate(args):
    """Command "generate": write a random instance file."""
    inst = generate_instance(args.teams, args.venues, args.days,
                             args.availability / 100.0, args.seed)
    save_instance(inst, args.out)
    print(inst.summary())
    print("Instance written to %s" % args.out)


def cmd_show(args):
    """Command "show": print the instance summary."""
    inst = load_instance(args.instance)
    print(inst.summary())


def build_parser():
    """Command line definition."""
    parser = argparse.ArgumentParser(
        description="Sports tournament scheduling with a genetic and a memetic "
                    "algorithm. Without a command the GUI starts.")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("generate", help="create a random instance file")
    p.add_argument("--teams", type=int, required=True)
    p.add_argument("--venues", type=int)
    p.add_argument("--days", type=int)
    p.add_argument("--availability", type=float, default=50.0, help="percent, default 50")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("show", help="print the summary of an instance file")
    p.add_argument("instance")
    p.set_defaults(func=cmd_show)

    return parser


def main(argv=None):
    """Start the GUI, or run a command when one is given."""
    args = build_parser().parse_args(argv)
    if args.command is None:
        try:
            from gui import launch
        except ImportError as err:
            print("The GUI needs PyQt6 and matplotlib (pip install -r requirements.txt).")
            print("Details: %s" % err)
            return 1
        return launch()
    try:
        args.func(args)
    except (InstanceError, ValueError, OSError) as err:
        print("Error: %s" % err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
