"""The errors a user can fix: a setting, an input file or the state of the lake or a run.

The command line prints these as one line naming the fix. Any other exception is a fault
in this code or a library and keeps its traceback.
"""


class InputError(ValueError):
    """A setting, input or stored state that the user can correct."""
