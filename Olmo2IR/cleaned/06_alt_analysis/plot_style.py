
import os
import matplotlib.pyplot as plt

DPI = 300

STYLE = {
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "legend.title_fontsize": 16,
    "figure.titlesize": 22,
    "lines.linewidth": 2.5,
    "lines.markersize": 9,
}

def apply_style():
    plt.rcParams.update(STYLE)


def save_and_show(fig, name, output_dir, dpi=DPI):
    os.makedirs(output_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"{name}.png"),
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.show()
    plt.close(fig)
