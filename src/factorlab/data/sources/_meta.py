"""Metadata containers that are cheap to carry in ``DataFrame.attrs``."""
from __future__ import annotations


class SharedList(list):
    """
    A list for ``DataFrame.attrs`` that is shared instead of copied.

    pandas deep-copies ``attrs`` on nearly every operation (each ``groupby``
    step, each arithmetic result). A plain list of a few hundred records in
    ``attrs`` therefore slows down every later computation on the panel. This
    list returns itself from ``copy`` and ``deepcopy``; treat it as read-only.
    """

    def __copy__(self) -> "SharedList":
        return self

    def __deepcopy__(self, memo) -> "SharedList":
        return self


class SharedDict(dict):
    """A dict for ``DataFrame.attrs`` that is shared instead of copied (see :class:`SharedList`)."""

    def __copy__(self) -> "SharedDict":
        return self

    def __deepcopy__(self, memo) -> "SharedDict":
        return self
