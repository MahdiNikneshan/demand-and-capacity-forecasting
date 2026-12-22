"""Figures for the README and the notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run import BEST

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def demand_and_slots(r, service="General practice", start="2025-09-01", days=28):
    f = r["forecasts"]
    g = f[(f["model"] == BEST) & (f["service"] == service) & (f["date"] >= start)].sort_values("date").head(days)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(g["date"], g["low"], g["high"], color=BLUE, alpha=0.15, lw=0, label="80% range")
    ax.plot(g["date"], g["forecast"], color=BLUE, label="Forecast demand")
    ax.step(g["date"], g["capacity"], where="mid", color=ORANGE, label="Slots")
    ax.plot(g["date"], g["demand"], "o", color=INK, ms=6, mec=SURFACE, mew=1, label="True demand")
    ax.set(ylim=(0, None), ylabel="Appointments per day", title=f"{service}: forecast demand against available slots")
    mondays = g.loc[g["date"].dt.day_of_week == 0, "date"]
    ax.set_xticks(mondays, [f"Mon {d.day} {d:%b}" for d in mondays])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    return fig


def lost_demand(r):
    t = r["capacity"]
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    series = (("lost", INK, "True"), (f"lost: {BEST}", BLUE, "Forecast, corrected for full days"),
              ("lost: Prophet + holidays", ORANGE, "Forecast, not corrected"))
    for offset, (column, color, label) in zip((0.26, 0, -0.26), series):
        ax.barh(y + offset, t[column], height=0.23, color=color, label=label)
        for yy, v in zip(y + offset, t[column]):
            ax.annotate(f"{v:,.0f}", (v, yy), (4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y, t.index, color=INK)
    ax.set(xlim=(0, 1.12 * t[[s[0] for s in series]].to_numpy().max()), xlabel="Patients who could not book, in 48 weeks",
           title="Lost demand per service")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=3)
    return fig


def monthly_steps(r, service="Dermatology"):
    """The steps of one monthly forecast, as demand per day."""
    s = r["latest"][r["latest"]["service"] == service].iloc[-1]
    last, target = s["month"] - pd.DateOffset(months=s["months_ahead"]), s["month"]
    steps = [(f"{last:%B}: demand per day", s["last_month_per_day"]), ("Without the seasonal effect", s["without_season"]),
             (f"After {s['months_ahead']} months of growth at {s['monthly_growth']:.1%}", s["after_growth"]),
             (f"{target:%B}, with its seasonal effect", s["per_day"]), (f"{target:%B}: what happened", s["actual"] / target.days_in_month)]
    y = np.arange(len(steps))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.barh(y, [v for _, v in steps], height=0.55, color=[BLUE] * 4 + [INK])
    for yy, (_, v) in zip(y, steps):
        ax.annotate(f"{v:.1f}", (v, yy), (5, 0), textcoords="offset points", va="center")
    ax.set_yticks(y, [n for n, _ in steps], color=INK)
    ax.set(xlim=(0, 1.12 * max(v for _, v in steps)), xlabel="Demand per day", title=f"{service}: a forecast you can explain line by line")
    ax.grid(axis="y", visible=False)
    return fig


def save_all(r, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    for name, fig in {"demand_and_slots": demand_and_slots(r), "lost_demand": lost_demand(r), "monthly_steps": monthly_steps(r)}.items():
        fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
