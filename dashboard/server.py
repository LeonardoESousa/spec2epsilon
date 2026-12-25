"""Optional same-origin Python service. All fit data are request-local."""
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from spec2epsilon.atlas import benchmark, solvents
from .build import render, records

app = FastAPI()
page = render(server=True)
refs = solvents().set_index("Solvent")


class Point(BaseModel):
    solvent: str = Field(max_length=100)
    epsilon: Optional[float] = Field(default=None, ge=1, allow_inf_nan=False)
    nr: Optional[float] = Field(default=None, ge=1, allow_inf_nan=False)
    energy: float = Field(gt=0, le=100, allow_inf_nan=False)


@app.get("/", response_class=HTMLResponse)
def home():
    return page


@app.post("/fit")
def fit(points: list[Point]):
    names = [p.solvent for p in points]
    if not 3 <= len(names) <= len(refs) or len(set(names)) != len(names) or not set(names) <= set(refs.index):
        raise HTTPException(422, "Use three or more distinct reference solvents")
    frame = refs.loc[names, ["epsilon", "nr"]].reset_index()
    for i, point in enumerate(points):
        if point.epsilon is not None:
            frame.at[i, "epsilon"] = point.epsilon
        if point.nr is not None:
            frame.at[i, "nr"] = point.nr
    frame = frame.assign(series="Sample", source="User", unit="eV", peak=[p.energy for p in points])
    try:
        fits, predictions = benchmark(False, data=frame)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"fit": records(fits)[0], "errors": records(predictions[["solvent", "error_meV"]])}
