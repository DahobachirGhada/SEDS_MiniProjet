"""AI tab of the Gradio app.

In app.py:
    from src.model.ui import build_ai_tab

    with gr.Tab("AI prediction"):
        build_ai_tab()

To open this tab alone, from the project folder:  python -m src.model.ui
"""
from __future__ import annotations

import time

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from src.data import PROCESSED_DIR
from src.model.monitoring import log_feedback, log_prediction
from src.model.predict import height_sports, predict, reference


def country_choices() -> list[tuple[str, str]]:
    """(name shown, NOC code) for every country with athletes in the dataset."""
    names = pd.read_csv(PROCESSED_DIR / "nocs.csv").set_index("noc")["country"]
    codes = reference()["noc"].unique()
    return sorted((f"{names.get(code, code)} ({code})", code) for code in codes)


def update_height(sport: str, gender: str):
    """Show height only where it was recorded, starting at the sport's average."""
    if sport not in height_sports():
        return gr.update(visible=False)
    df = reference()
    heights = df.loc[(df["sport"] == sport) & (df["gender"] == gender), "height"]
    average = round(heights.mean()) if heights.notna().any() else 175
    return gr.update(visible=True, value=average)


def explanation_chart(explanation: list[dict]) -> go.Figure:
    rows = explanation[::-1]  # Plotly draws from the bottom up
    values = [row["contribution"] for row in rows]
    fig = go.Figure(go.Bar(
        x=values, y=[row["feature"] for row in rows], orientation="h",
        marker_color=["#2a78d6" if value >= 0 else "#d65f2a" for value in values],
        hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_layout(
        title="What influenced this prediction (SHAP values)",
        xaxis_title="← lowers the chance | raises the chance →",
        yaxis={"automargin": True}, height=380, margin={"l": 10, "r": 20, "t": 50, "b": 50})
    return fig


def run_prediction(age, gender, sport, country, n_events, height):
    inputs = {"age": age, "gender": gender, "sport": sport, "country": country,
              "n_events": n_events, "height": height if sport in height_sports() else None}
    start = time.perf_counter()
    try:
        result = predict(inputs)
    except (ValueError, FileNotFoundError) as error:
        raise gr.Error(str(error)) from error
    latency_ms = (time.perf_counter() - start) * 1000
    prediction_id = log_prediction(inputs, result, latency_ms)

    average = reference().loc[reference()["sport"] == sport, "is_medallist"].mean()
    summary = (f"## {result['label']}\n"
               f"**{result['confidence']:.0%}** estimated chance of winning a medal. "
               f"On average, {average:.0%} of the athletes in {sport} won one.")
    return summary, explanation_chart(result["explanation"]), prediction_id, ""


def send_feedback(prediction_id: str, value: str):
    """Save one feedback per prediction."""
    if not prediction_id:
        return "", "Make a new prediction first."
    log_feedback(prediction_id, value)
    return "", "Thank you, your feedback was saved."


def build_ai_tab() -> None:
    """Call inside an existing gr.Blocks or gr.Tab."""
    gr.Markdown(
        "# Medal prediction\n"
        "Estimates an athlete's chance of winning a medal at Paris 2024, with a model trained "
        "on that edition's athletes. The model is limited because it has no past results: "
        "about 3 in 10 athletes it calls contenders won a medal in our test.")
    prediction_id = gr.State("")
    with gr.Row():
        with gr.Column(scale=2):
            country = gr.Dropdown(country_choices(), value="ALG", label="Country")
            sport = gr.Dropdown(sorted(reference()["sport"].unique()), value="Boxing", label="Sport")
            gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
            age = gr.Slider(12, 65, value=25, step=1, label="Age")
            height = gr.Slider(140, 222, value=170, step=1, label="Height (cm)")
            with gr.Accordion("More options", open=False):
                n_events = gr.Slider(1, 9, value=1, step=1, label="Number of events")
            button = gr.Button("Predict", variant="primary")
        with gr.Column(scale=3):
            summary = gr.Markdown("Choose an athlete's details, then press **Predict**.")
            chart = gr.Plot(show_label=False)
            gr.Markdown("Is this prediction useful?")
            with gr.Row():
                up = gr.Button("Yes")
                down = gr.Button("No")
            message = gr.Markdown()
            gr.Markdown("*Inputs, predictions and feedback are recorded to monitor the model.*")

    for field in (sport, gender):
        field.change(update_height, [sport, gender], height)
    button.click(run_prediction, [age, gender, sport, country, n_events, height],
                 [summary, chart, prediction_id, message])
    up.click(lambda pid: send_feedback(pid, "up"), prediction_id, [prediction_id, message])
    down.click(lambda pid: send_feedback(pid, "down"), prediction_id, [prediction_id, message])


if __name__ == "__main__":
    with gr.Blocks(title="Medal prediction") as demo:
        build_ai_tab()
    demo.launch()
