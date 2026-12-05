"""Tk desktop entry point for selecting scenarios and inspecting hedge results."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import math
import re
import tkinter as tk
from tkinter import ttk
from typing import Callable

import sv_ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .data import BUILT_IN, PriceData, download_history, download_quote
from .experiment import STRATEGIES, Scenario, Simulation, metrics, plot_results, simulate
from .hedging import HedgeSpec
from .pricing import black_scholes
from .simulation import PathSpec
from .theme import THEME_COLORS, load_theme, save_theme, style_figure, theme_file

FIELDS = (
    ("Ticker", "ticker", "NVDA", ()), ("History", "period", "2y", ("6mo", "1y", "2y", "5y")),
    ("Path model", "model", "bootstrap", ("bootstrap", "gbm", "merton", "heston")),
    ("Short position", "option", "call", ("call", "put", "straddle")),
    ("Strike (blank = ATM)", "strike", "", ()), ("Trading days", "days", "21", ()),
    ("Model IV, %", "iv", "55", ()), ("Path volatility, %", "vol", "40", ()),
    ("Dividend yield, %", "dividend", "0", ()), ("Stock fees, bps", "fee", "5", ()),
    ("Stock borrow, bps/year", "stock_borrow", "0", ()),
    ("Fixed threshold, shares", "threshold", "10", ()), ("CARA aversion", "aversion", "0.001", ()),
    ("Midpoint stress, %", "jump", "20", ()), ("Paths", "count", "10000", ()), ("Seed", "seed", "42", ()),
)


class HedgeApp:
    def __init__(self, window: tk.Tk) -> None:
        self.window = window
        self.window.title("Delta Hedging Lab")
        self.window.geometry("1320x820")
        self.window.minsize(1100, 700)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending: Future | None = None
        self.pending_kind = ""
        self.data = BUILT_IN
        self.last_result: Simulation | None = None
        self.auto = tk.BooleanVar(value=False)
        self.whole_shares = tk.BooleanVar(value=False)
        self.dark = tk.BooleanVar(value=load_theme(theme_file()) == "dark")
        self.controls: dict[str, tk.StringVar] = {}
        root = ttk.Frame(window, padding=12)
        root.pack(fill="both", expand=True)
        banner = ttk.Frame(root)
        banner.pack(fill="x")
        ttk.Label(banner, text="Delta Hedging Lab", font=("Segoe UI", 22, "bold")).pack(side="left")
        ttk.Checkbutton(banner, text="Dark theme", variable=self.dark, command=self.toggle_theme).pack(side="right")
        self.quote_label = ttk.Label(root, wraplength=950)
        self.quote_label.pack(anchor="w", pady=6)
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        controls = ttk.Frame(body, padding=(0, 0, 12, 0))
        controls.pack(side="left", anchor="n")

        for row, (title, key, initial, choices) in enumerate(FIELDS):
            value = tk.StringVar(value=initial)
            self.controls[key] = value
            ttk.Label(controls, text=title).grid(row=row, column=0, sticky="w", pady=2, padx=(0, 5))
            widget = (ttk.Combobox(controls, textvariable=value, width=12, values=choices, state="readonly")
                      if choices else ttk.Entry(controls, textvariable=value, width=15))
            widget.grid(row=row, column=1, sticky="ew", pady=2)
        self.refresh = ttk.Button(controls, text="Refresh prices", command=self.refresh_prices)
        self.calculate = ttk.Button(controls, text="Run simulation", command=self.calculate_scenarios)
        ttk.Checkbutton(controls, text="Trade whole shares", variable=self.whole_shares,
                        command=self.settings_changed).grid(row=len(FIELDS), columnspan=2, sticky="w")
        self.refresh.grid(row=len(FIELDS)+1, columnspan=2, sticky="ew", pady=(10, 4))
        self.calculate.grid(row=len(FIELDS)+2, columnspan=2, sticky="ew")
        ttk.Checkbutton(controls, text="Poll price every minute", variable=self.auto,
                        command=self.request_auto_quote).grid(row=len(FIELDS)+3, columnspan=2, sticky="w", pady=5)

        tabs = ttk.Notebook(body)
        tabs.pack(side="left", fill="both", expand=True)
        charts = ttk.Frame(tabs, padding=7)
        tabs.add(charts, text="Charts and results")
        self.result_label = ttk.Label(charts, wraplength=720)
        self.result_label.pack(anchor="w")
        self.figure = Figure(figsize=(9, 3.6), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=charts)
        self.toolbar = NavigationToolbar2Tk(self.canvas, charts, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.table = self.table_for(charts, ("Scenario", "Policy", "Mean P&L", "P5", "Worst 5% mean", "Loss rate", "Mean fees"), 10)
        attr = ttk.Frame(tabs, padding=7)
        tabs.add(attr, text="Attribution")
        selector_row = ttk.Frame(attr)
        selector_row.pack(fill="x", pady=6)
        ttk.Label(selector_row, text="Mean pathwise P&L by factor").pack(side="left")
        self.attribution_policy = ttk.Combobox(
            selector_row, values=[name for name, _, _ in STRATEGIES], state="readonly", width=22,
        )
        self.attribution_policy.current(len(STRATEGIES) - 1)
        self.attribution_policy.pack(side="left", padx=12)
        self.attribution_policy.bind("<<ComboboxSelected>>", self.show_attribution)
        self.attribution = self.table_for(attr, ("Factor", "Base", "Stress"), 10, expand=True)
        method = ttk.Frame(tabs, padding=12)
        tabs.add(method, text="Method")
        self.method = tk.Text(method, wrap="word", padx=12, pady=10, font=("Segoe UI", 11))
        self.method.pack(fill="both", expand=True)
        self.method.insert("1.0", "See README.md and notebooks/hedge_research.ipynb for the formulas, test "
                           "design and reproducible study.\n\nA blank strike uses the current spot at the start of "
                           "each run. P&L is per short position, with a 100-share multiplier. Prices "
                           "are expressed in the listing's quote units. The dashboard uses model "
                           "marks. Heston mode scales those marks with the simulated variance path.\n\n"
                           "Funding defaults to 4% cash interest and 6% borrowing. Stock execution costs are "
                           "proportional. The attribution tab reports signed contributions to terminal P&L.")
        self.method.configure(state="disabled")
        self.status = ttk.Label(root, wraplength=1050)
        self.status.pack(anchor="w", pady=(7, 0))
        for value in self.controls.values():
            value.trace_add("write", self.settings_changed)
        self.apply_theme()
        self.update_quote()
        self.calculate_scenarios()
        self.window.after(100, self.poll_work)
        self.window.after(60_000, self.auto_refresh)

    @staticmethod
    def table_for(parent: ttk.Frame, titles: tuple[str, ...], rows: int, expand: bool = False) -> ttk.Treeview:
        columns = tuple(str(i) for i in range(len(titles)))
        table = ttk.Treeview(parent, columns=columns, show="headings", height=rows)
        for column, title in zip(columns, titles):
            table.heading(column, text=title)
            table.column(column, width=110, minwidth=65)
        table.pack(fill="both" if expand else "x", expand=expand)
        return table

    def apply_theme(self) -> str:
        name = "dark" if self.dark.get() else "light"
        sv_ttk.set_theme(name)
        colors = THEME_COLORS[name]
        self.window.configure(background=colors.window)
        self.method.configure(background=colors.panel, foreground=colors.text)
        self.canvas.get_tk_widget().configure(background=colors.window)
        self.toolbar.configure(background=colors.window)
        refresh_icon = getattr(self.toolbar, "_set_image_for_button", None)
        for widget in self.toolbar.winfo_children():
            if isinstance(widget, tk.Label):
                widget.configure(background=colors.window, foreground=colors.text)
            elif isinstance(widget, tk.Frame):
                widget.configure(background=colors.grid)
            elif refresh_icon and isinstance(widget, (tk.Button, tk.Checkbutton)):
                widget.configure(background=colors.window, foreground=colors.text,
                                 activebackground=colors.hover, activeforeground=colors.text)
                if isinstance(widget, tk.Checkbutton):
                    widget.configure(selectcolor=colors.hover)
                refresh_icon(widget)
        style_figure(self.figure, colors)
        self.canvas.draw_idle()
        return name

    def toggle_theme(self) -> None:
        name = self.apply_theme()
        try:
            save_theme(theme_file(), name)
        except OSError:
            self.status.configure(text="Theme changed. Could not save the preference.")

    def number(self, name: str, low: float, high: float, integer: bool = False) -> float | int:
        text = self.controls[name].get().strip().replace(",", ".")
        try:
            value = int(text) if integer else float(text)
        except ValueError as error:
            raise ValueError(f"Enter a number for {name}.") from error
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        return value

    def ticker(self) -> str:
        value = self.controls["ticker"].get().strip().upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,15}", value):
            raise ValueError("Enter a Yahoo ticker such as NVDA or AIR.PA.")
        return value

    def matching_source(self) -> bool:
        return self.ticker() == self.data.ticker and (
            not self.data.period or self.data.period == self.controls["period"].get())

    def hedge_spec(self) -> HedgeSpec:
        strike = self.number("strike", .00001, 1_000_000) if self.controls["strike"].get().strip() else self.data.quote.price
        return HedgeSpec(
            strike=strike, option=self.controls["option"].get(), iv=self.number("iv", 1, 300) / 100,
            dividend=self.number("dividend", 0, 50) / 100, fee_bps=self.number("fee", 0, 500),
            threshold=self.number("threshold", 0, 100), risk_aversion=self.number("aversion", .000001, 10),
            stochastic_marks=self.controls["model"].get() == "heston",
            stock_borrow_bps=self.number("stock_borrow", 0, 10_000),
            round_shares=self.whole_shares.get(),
        )

    def update_quote(self) -> None:
        quote = self.data.quote
        text = f"{self.data.ticker} · {quote.price:,.2f} · {quote.time} · {quote.source}"
        try:
            if self.matching_source():
                spec = self.hedge_spec()
                tau = self.number("days", 5, 90, integer=True) / 252
                mark = black_scholes(quote.price, spec.strike, tau, spec.rate, spec.iv, spec.dividend, spec.option)
                text += f" · Model mark {mark.value * 100:,.2f} · Target {mark.delta * 100:.2f} shares"
            else:
                text += " · Refresh prices for the selected listing."
        except ValueError:
            pass
        self.quote_label.configure(text=text)

    def settings_changed(self, *_: str) -> None:
        self.update_quote()
        if self.pending is None:
            self.status.configure(text="Settings changed. Run the simulation to refresh the charts.")

    def submit(self, kind: str, message: str, function: Callable, *args: object) -> None:
        if self.pending is not None:
            return
        self.pending_kind = kind
        self.pending = self.worker.submit(function, *args)
        self.refresh.state(["disabled"])
        self.calculate.state(["disabled"])
        self.status.configure(text=message)

    def refresh_prices(self) -> None:
        try:
            ticker = self.ticker()
            self.submit("data", f"Loading {ticker}…", download_history, ticker, self.controls["period"].get())
        except ValueError as error:
            self.status.configure(text=str(error))

    def calculate_scenarios(self) -> None:
        try:
            if not self.matching_source():
                raise ValueError("Refresh prices for this ticker and period first.")
            steps = int(self.number("days", 5, 90, True))
            hedge = self.hedge_spec()
            paths = PathSpec(
                model=self.controls["model"].get(), years=steps / 252, steps=steps,
                count=int(self.number("count", 100, 30_000, True)),
                seed=int(self.number("seed", 0, 4_294_967_295, True)),
                vol=self.number("vol", 1, 300) / 100, dividend=hedge.dividend,
            )
            scenario = Scenario(self.data.quote.price, paths, hedge, self.number("jump", -95, 200) / 100)
            self.submit("simulation", "Running scenarios…", simulate, self.data.closes, scenario)
        except ValueError as error:
            self.status.configure(text=str(error))

    def request_auto_quote(self) -> None:
        try:
            if self.auto.get() and self.data.period and self.matching_source():
                self.submit("quote", "Refreshing quote…", download_quote, self.data.ticker)
        except ValueError:
            pass

    def auto_refresh(self) -> None:
        self.request_auto_quote()
        self.window.after(60_000, self.auto_refresh)

    def poll_work(self) -> None:
        if self.pending is not None and self.pending.done():
            future, kind = self.pending, self.pending_kind
            self.pending = None
            self.refresh.state(["!disabled"])
            self.calculate.state(["!disabled"])
            try:
                output = future.result()
                if kind == "simulation":
                    self.show_results(output, self.data)
                else:
                    self.data = output if kind == "data" else replace(self.data, quote=output)
                    self.update_quote()
                    self.status.configure(text="Price updated. Charts show the last completed run.")
            except Exception as error:
                self.status.configure(text=f"Error: {error}")
        self.window.after(100, self.poll_work)

    def show_results(self, result: Simulation, data: PriceData) -> None:
        plot_results(self.figure, result)
        style_figure(self.figure, THEME_COLORS["dark" if self.dark.get() else "light"])
        self.canvas.draw_idle()
        self.table.delete(*self.table.get_children())
        for scenario, rows in (("Base", result.base), ("Stress", result.stress)):
            for (policy, _, _), row in zip(STRATEGIES, rows):
                mean, p5, tail, loss, fees = metrics(row)
                self.table.insert("", "end", values=(scenario, policy, f"{mean:,.2f}", f"{p5:,.2f}",
                                                     f"{tail:,.2f}", f"{loss:.1%}", f"{fees:,.2f}"))
        self.last_result = result
        self.show_attribution()
        spec = result.settings
        self.result_label.configure(text=(
            f"{data.ticker} · {spec.paths.model} · short {spec.hedge.option} · {spec.paths.count:,} paths · "
            f"S₀ {spec.spot:.2f} · K {spec.hedge.strike:.2f} · market history {data.history}\n"
            f"Model premium {result.premium:,.2f} · mark IV {spec.hedge.iv:.1%} · historical vol {result.observed_vol:.1%}"
        ))
        self.status.configure(text="Simulation complete. Values are in the listing's quote units.")

    def show_attribution(self, _event: tk.Event | None = None) -> None:
        if self.last_result is None:
            return
        index = self.attribution_policy.current()
        if index < 0:
            return
        base, stress = self.last_result.base[index], self.last_result.stress[index]
        self.attribution.delete(*self.attribution.get_children())
        for name, values in base.attribution.items():
            self.attribution.insert("", "end", values=(name.replace("_", " ").title(),
                                    f"{values.mean():,.2f}", f"{stress.attribution[name].mean():,.2f}"))
        self.attribution.insert("", "end", values=("Total", f"{base.pnl.mean():,.2f}", f"{stress.pnl.mean():,.2f}"))

    def close(self) -> None:
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


def main() -> None:
    window = tk.Tk()
    HedgeApp(window)
    window.mainloop()


if __name__ == "__main__":
    main()
