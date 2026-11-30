import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    import marimo as mo
    from red_patterns.single_run_view import app as single_run_view


@app.cell
def _():
    path = mo.ui.text(
        value=os.getenv("RP_RUN", ""), label="Result HDF5 path", full_width=True
    )
    mo.vstack([mo.md("# Inspect a simulation"), path])
    return (path,)


@app.cell
async def _(path):
    mo.stop(not path.value, mo.md("Enter a run.h5 path."))
    (await single_run_view.embed(defs={"run_path": path.value})).output
    return


if __name__ == "__main__":
    app.run()
