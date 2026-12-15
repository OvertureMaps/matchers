# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Match road lines to each other: alignment, features and model scoring for one pair at a time.

This package never imports ``crosswalk`` (the lab), and importing it loads nothing heavy.
"""

# Score rows carry the engine contract version. The distribution version comes
# from the package's Git tags and can change independently.
__version__ = "0.7.1"
