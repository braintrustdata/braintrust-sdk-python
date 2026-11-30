import sys
from argparse import RawDescriptionHelpFormatter
from functools import wraps


def add_deprecated_parser(subparsers, name, summary, parents, handler, *, deprecation):
    parser = subparsers.add_parser(
        name,
        help=f"{summary} (deprecated)",
        description=f"{summary}.\n\n{deprecation}",
        formatter_class=RawDescriptionHelpFormatter,
        parents=parents,
    )

    @wraps(handler)
    def run(args):
        print("Warning: " + deprecation.replace("\n", " "), file=sys.stderr)
        return handler(args)

    parser.set_defaults(func=run)
    return parser
