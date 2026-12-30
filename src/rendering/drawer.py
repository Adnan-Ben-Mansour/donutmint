from pathlib import Path

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

plt.style.use(["science"])

type Color = tuple[float, float, float] | tuple[float, float, float, float] | str


class Drawer:
    """Matplotlib empty canvas for drawing."""

    def __init__(
        self,
        width: float,
        height: float,
        dpi: int = 300,
    ):
        self.width = width
        self.height = height
        self.dpi = dpi

        self.fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.pt_per_unit = 72 / self.dpi

        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def save(
        self,
        output: str | Path = "./outputs/temp.pdf",
    ):
        self.fig.savefig(output)
        plt.close(self.fig)
