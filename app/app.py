"""Shiny app: expected cyclists per hour at the counting stations nearest to a location.

Run locally:
    shiny run app/app.py
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import pandas as pd
from ipyleaflet import CircleMarker, LayerGroup, Map, Marker
from ipywidgets import HTML
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_widget

from bikecast import calendar_be
from bikecast.predict import Forecaster, haversine_km

fc = Forecaster.load()

WEATHER_INPUTS = {
    "temperature_2m": ("Temperature (°C)", 12),
    "apparent_temperature": ("Feels like (°C)", 10),
    "relative_humidity_2m": ("Relative humidity (%)", 75),
    "cloud_cover": ("Cloud cover (%)", 60),
    "wind_speed_10m": ("Wind speed (km/h)", 12),
    "precipitation": ("Precipitation (mm/h)", 0.0),
    "rain": ("Rain (mm/h)", 0.0),
    "sunshine_duration": ("Sunshine (s/h)", 1200),
}
COLORS = ["#2f6fb0", "#e07b39", "#3a9a5b", "#9b59b6", "#c0392b"]
ALL_STATIONS = fc.sites[fc.sites["site_id"].isin(fc.site_categories)]

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_numeric("lat", "Latitude", 51.2194, step=0.001),
        ui.input_numeric("lon", "Longitude", 4.4025, step=0.001),
        ui.input_date("day", "Date", value=dt.datetime.now(ZoneInfo("Europe/Brussels")).date() + dt.timedelta(days=1)),
        ui.input_slider("hour", "Hour", 0, 23, 8),
        ui.input_slider("k", "Stations to compare", 1, 5, 3),
        ui.input_radio_buttons("wx_mode", "Weather", {"auto": "Automatic", "manual": "Enter manually"}),
        ui.panel_conditional(
            "input.wx_mode === 'manual'",
            *[ui.input_numeric(k, label, v) for k, (label, v) in WEATHER_INPUTS.items()],
        ),
        width=300,
    ),
    ui.layout_columns(
        ui.value_box("Nearest station", ui.output_text("vb_station"), ui.output_text("vb_dist")),
        ui.value_box("Expected cyclists this hour", ui.output_text("vb_pred")),
        ui.value_box("Typical for this hour", ui.output_text("vb_typical")),
    ),
    ui.output_text("context"),
    ui.layout_columns(
        ui.card(ui.card_header("Hour by hour"), ui.output_plot("profile", height="320px")),
        ui.card(ui.card_header("Stations (grey: all counters, click a dot for its name)"), output_widget("map")),
        col_widths=[7, 5],
    ),
    ui.card(ui.card_header("Selected hour"), ui.output_data_frame("table")),
    ui.card(
        ui.card_header("About"),
        ui.markdown(
            "Predictions come from a LightGBM model trained on AWV bicycle counts (2019 to 2026) with "
            "Open-Meteo weather, Belgian holidays, Flemish school holidays and the surroundings of each "
            "station. Public and school holidays are filled in from the date. Weather comes from the "
            "Open-Meteo forecast for the next 15 days, otherwise from the station's historical average. "
            "*Typical* is the average observed count for the same month, day type and hour."
        ),
    ),
    title="Flanders bike traffic forecast",
)


def server(input, output, session):
    @reactive.calc
    def stations():
        return fc.nearest(input.lat(), input.lon(), k=input.k())

    @reactive.calc
    def result():
        manual = {k: input[k]() for k in WEATHER_INPUTS} if input.wx_mode() == "manual" else None
        return fc.day_profile(stations(), input.day(), input.wx_mode(), manual)

    @reactive.calc
    def at_hour():
        prof, _ = result()
        row = prof[prof["timing"].dt.hour == input.hour()]
        return stations().merge(row, on="site_id")

    @render.text
    def vb_station():
        return str(stations().iloc[0]["name"])

    @render.text
    def vb_dist():
        return f"{stations().iloc[0]['distance_km']:.1f} km away"

    @render.text
    def vb_pred():
        return f"{at_hour().iloc[0]['predicted']:.0f}"

    @render.text
    def vb_typical():
        t = at_hour().iloc[0]["typical_count"]
        return "no history" if pd.isna(t) else f"{t:.0f}"

    @render.text
    def context():
        day = pd.Series(pd.to_datetime([input.day()]))
        holiday = "public holiday" if calendar_be.is_public_holiday(day).iloc[0] else "no public holiday"
        school = calendar_be.school_holiday_type(day).iloc[0]
        school = "no school holiday" if school == "none" else f"{school} school holiday"
        return f"{pd.Timestamp(input.day()):%A %d %B %Y}: {holiday}, {school}. Weather: {result()[1]}."

    @render.plot
    def profile():
        prof, _ = result()
        fig, ax = plt.subplots(layout="constrained")
        for color, (_, s) in zip(COLORS, stations().iterrows()):
            p = prof[prof["site_id"] == s["site_id"]]
            ax.plot(p["timing"].dt.hour, p["predicted"], color=color, lw=2, label=s["name"])
            ax.plot(p["timing"].dt.hour, p["typical_count"], color=color, lw=1, ls="--", alpha=0.7)
        ax.axvline(input.hour(), color="#888", lw=0.8)
        ax.set_xlabel("hour", fontsize=7)
        ax.set_ylabel("cyclists per hour (dashed: typical)", fontsize=7)
        ax.set_xticks(range(0, 24, 3))
        ax.tick_params(labelsize=6.5)
        ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
        return fig

    @render_widget
    def map():
        st = stations()
        lats = [input.lat(), *st["lat"]]
        lons = [input.lon(), *st["lon"]]
        span = st["distance_km"].max()
        zoom = 14 if span < 1 else 13 if span < 2.5 else 12 if span < 5 else 11 if span < 10 else 10 if span < 25 else 9
        m = Map(center=((min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2), zoom=zoom, scroll_wheel_zoom=True)
        background = []
        for _, a in ALL_STATIONS[~ALL_STATIONS["site_id"].isin(st["site_id"])].iterrows():
            dot = CircleMarker(location=(a["lat"], a["lon"]), radius=4, color="#777", weight=1,
                               fill_color="#999", fill_opacity=0.6)
            dot.popup = HTML(str(a["name"]))
            background.append(dot)
        m.add(LayerGroup(layers=background, name="all stations"))
        m.add(Marker(location=(input.lat(), input.lon()), draggable=False, title="your location"))
        # Counters often come in pairs, one on each side of the road, only metres apart.
        # Shift a marker sideways when it would cover one that is already drawn.
        step = 16 * 360 / (256 * 2**zoom)  # about 16 pixels in degrees of longitude
        drawn = []
        for color, (_, s) in zip(COLORS, st.iterrows()):
            overlaps = sum(haversine_km(s["lat"], s["lon"], [d[0]], [d[1]])[0] < 0.15 for d in drawn)
            drawn.append((s["lat"], s["lon"]))
            marker = CircleMarker(location=(s["lat"], s["lon"] + overlaps * step), radius=9, color="white",
                                  weight=2, fill_color=color, fill_opacity=1.0, name=str(s["name"]))
            marker.popup = HTML(f"<b>{s['name']}</b><br>{s['distance_km']:.1f} km away")
            m.add(marker)
        return m

    @render.data_frame
    def table():
        t = at_hour()
        out = pd.DataFrame({
            "Station": t["name"],
            "Distance (km)": t["distance_km"].round(1),
            "Expected": t["predicted"].round(0),
            "Typical": t["typical_count"].round(0),
        })
        out["Difference"] = out["Expected"] - out["Typical"]
        return out


app = App(app_ui, server)
