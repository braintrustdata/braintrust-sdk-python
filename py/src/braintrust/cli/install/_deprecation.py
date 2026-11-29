import textwrap
from functools import wraps

from .._deprecation import add_deprecated_parser as _add_deprecated_parser


DEPRECATION = (
    "The braintrust install commands are deprecated.\n"
    "Use the CloudFormation guide for existing stacks:\n"
    "https://docs.braintrust.dev/admin/self-hosting/aws-cloudformation"
)


def add_deprecated_parser(subparsers, name, summary, parents, handler):
    @wraps(handler)
    def run(args):
        try:
            return handler(args)
        except ModuleNotFoundError as exc:
            if exc.name not in {"boto3", "botocore"}:
                raise
            raise ModuleNotFoundError(
                textwrap.dedent(
                    f"""\
                    At least one dependency not found: {str(exc)!r}
                    It is possible that braintrust was installed without the CLI dependencies. Run:

                      pip install 'braintrust[cli]'

                    to install braintrust with the CLI dependencies (make sure to quote 'braintrust[cli]')."""
                )
            ) from exc

    return _add_deprecated_parser(subparsers, name, summary, parents, run, deprecation=DEPRECATION)
