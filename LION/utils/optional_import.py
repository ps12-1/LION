# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""Optional libraries (TIGRE, tomosipo, mrpro, spyrit, ...) are imported only
where they are used, through ``import_optional``: ``import LION`` doesn't load
them, and a missing one gives a clear error at the point of use. What a
library is for and how to install it is written next to the code that uses it.
"""

import importlib
from types import ModuleType


def import_optional(module: str, feature: str, missing: str) -> ModuleType:
    """The module ``module`` (e.g. ``"tigre.utilities.pytorch_bindings"``),
    imported, or an ImportError saying that ``feature`` (what needs it, e.g.
    "fdk") needs it, why it failed, and ``missing`` (what it is part of and how
    to install it)."""
    try:
        return importlib.import_module(module)
    except (ImportError, OSError) as error:  # compiled libraries can fail to load
        raise ImportError(
            f"{feature} needs `{module}`, which is not available: {error}. {missing}"
        ) from error
