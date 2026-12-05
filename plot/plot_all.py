"""Rebuild all data-driven manuscript and Supporting Information figures directly in Python."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import plot_figure3
import plot_figure4_and_s1_s4
import plot_figure5
import plot_figure_s5


def main() -> None:
    plot_figure3.main()
    plot_figure4_and_s1_s4.main()
    plot_figure5.main()
    plot_figure_s5.main()
    print("All figures rebuilt in plot/figures/.")


if __name__ == "__main__":
    main()
