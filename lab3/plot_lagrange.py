"""Строит иллюстрации для варианта 18 из отчёта ЛР-3."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def objective(x, y, z):
    return x**2 + y**2 + 2*z**2


def main():
    # 2x+λ=0, 2y+λ=0, 4z+λ=0, x+y+z=4.
    x0, y0, z0, _ = np.linalg.solve(
        [[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 4, 1], [1, 1, 1, 0]],
        [0, 0, 0, 4],
    )
    f_min = objective(x0, y0, z0)

    fig, (section, projection) = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    fig.suptitle("Геометрия метода множителей Лагранжа — вариант 18", fontsize=16)

    # Ортонормальные координаты сечения x=y: (x,y,z)=(s/√2,s/√2,z).
    s = np.linspace(-3.8, 4.8, 450)
    z_grid = np.linspace(-2.8, 3.8, 450)
    S, Z = np.meshgrid(s, z_grid)
    section.set(xlim=(s[0], s[-1]), ylim=(z_grid[0], z_grid[-1]),
                xlabel=r"$s=(x+y)/\sqrt{2}$", ylabel="$z$",
                title="Сечение пространства плоскостью x = y")
    contours = section.contour(S, Z, objective(S/np.sqrt(2), S/np.sqrt(2), Z),
                               levels=[3, f_min, 10, 15], colors=["#748090", "#e17a00", "#748090", "#748090"],
                               linewidths=[1, 2.5, 1, 1])
    section.clabel(contours, fmt="%g")
    section.plot(s, 4 - np.sqrt(2)*s, color="#176ba0", label=r"Допустимая прямая $\sqrt{2}s+z=4$")
    s0 = (x0 + y0)/np.sqrt(2)
    section.scatter(s0, z0, color="#b51d45", zorder=5, label=r"Кандидат $P_*$")
    normal = np.array([np.sqrt(2), 1])
    normal /= np.linalg.norm(normal)
    tip = np.array([s0, z0]) + 1.15*normal
    section.annotate("", xy=tip, xytext=(s0, z0),
                     arrowprops=dict(arrowstyle="->", color="#65358d", lw=2))
    section.annotate(r"$\nabla f \parallel \nabla h$", tip, xytext=(5, 5),
                     textcoords="offset points", color="#65358d")
    section.legend(loc="lower left", fontsize=9)

    # Каждая пара (x,y) задаёт ровно одну допустимую точку (x,y,4-x-y).
    grid = np.linspace(-1.6, 4.8, 450)
    X, Y = np.meshgrid(grid, grid)
    projection.set(xlabel="$x$", ylabel="$y$", title="Линии уровня на допустимой плоскости\n(проекция на xy; z = 4 − x − y)")
    restricted = objective(X, Y, 4-X-Y)
    levels = [7, 9, 13, 20, 32, 50]
    projection.contourf(X, Y, restricted, levels=[f_min, *levels, float(restricted.max())], cmap="Blues")
    contours = projection.contour(X, Y, restricted, levels=levels, colors="#17527b", linewidths=1)
    projection.clabel(contours, fmt="%g")
    projection.scatter(x0, y0, color="#b51d45", zorder=5)
    projection.annotate(r"$P_*:\ f=6.4$", (x0, y0), xytext=(14, -22), textcoords="offset points",
                        color="#8a1635", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color="#8a1635"))

    for ax in (section, projection):
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)

    output = Path(__file__).with_name("lagrange_geometry.png")
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(output.name)


if __name__ == "__main__":
    main()
