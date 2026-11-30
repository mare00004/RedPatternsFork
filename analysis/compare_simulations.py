import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    import marimo as mo
    from red_patterns.runs import RunData
    from red_patterns.measurements import compare_fields
    from red_patterns.plots import comparison_figure


@app.cell
def _():
    reference = mo.ui.text(
        value=os.getenv("RP_REFERENCE", ""), label="Reference run.h5"
    )
    candidate = mo.ui.text(value=os.getenv("RP_RUN", ""), label="Candidate run.h5")
    mo.vstack(
        [mo.md("# Compare complete simulations"), mo.hstack([reference, candidate])]
    )
    return candidate, reference


@app.cell
def _(candidate, reference):
    mo.stop(
        not (candidate.value and reference.value),
        mo.md("Choose a reference and candidate run."),
    )
    pair = compare_fields(
        RunData.from_h5(reference.value), RunData.from_h5(candidate.value)
    )
    frame = mo.ui.slider(
        0, len(pair["time"]) - 1, value=len(pair["time"]) - 1, label="Saved frame"
    )
    mo.vstack(
        [
            mo.md(
                f"**RMSE** {pair['rmse']:.5g} volume fraction · **Relative L²** "
                f"{pair['relative_l2']:.5g} ({pair['relative_l2_status']})"
            ),
            frame,
        ]
    )
    return frame, pair


@app.cell
def _(frame, pair):
    comparison_figure(pair, frame.value)
    return


if __name__ == "__main__":
    app.run()
