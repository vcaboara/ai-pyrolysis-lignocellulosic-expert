import argparse


def positive_int(value: str) -> int:
    """Parse a command-line value that must be a positive integer.

    Args:
        value: String value provided for a positive-integer CLI option.

    Returns:
        The parsed positive integer.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive integer.
    """
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed
