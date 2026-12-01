"""Step 0 - Data audit: what each dataset offers around the measurement sites.

Answers the proposal's question "is this the best data for the job?" with
numbers: how many features each source contributes inside the study area and
what role it plays.  Writes ``results/data_audit.csv``.
"""
import _bootstrap  # noqa: F401
import pandas as pd

from princeton_noise import config as C
from princeton_noise import io as IO


def main():
    sites = IO.load_noise()
    env = IO.load_environment(sites)
    area = env["area"]
    rows = []
    for layer in IO.OSM_LAYERS:
        rows.append(("OpenStreetMap", layer, len(env[layer]), "environmental features"
                     if layer != "landuse" else "land-use context (shares captured via green layer)"))
    st = IO.load_aadt_stations(area)
    rows.append(("NJDOT AADT counts", "count stations", len(st), "traffic volume on nearby roads"))
    fc = IO.load_functional_class()
    rows.append(("NJDOT functional class", "road segments", int(fc.intersects(area).sum()),
                 "default traffic volume by road class"))
    dv = IO.load_dvrpc_princeton()
    rows.append(("DVRPC counts", "Princeton volume counts", len(dv), "traffic volume by street name"))
    cb = IO.load_county_boundary()
    rows.append(("Mercer County boundary", "polygon", len(cb), "context; frame for the county-wide extension"))
    audit = pd.DataFrame(rows, columns=["source", "layer", "records_in_study_area", "role"])

    roads = env["roads"]
    extra = pd.DataFrame({
        "source": "OpenStreetMap", "layer": "road attribute coverage",
        "records_in_study_area": [int(roads.lanes.notna().sum()), int(roads.maxspeed.notna().sum()), len(roads)],
        "role": ["roads with a lanes tag", "roads with a maxspeed tag", "roads total"]})
    audit = pd.concat([audit, extra], ignore_index=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    audit.to_csv(C.RESULTS_DIR / "data_audit.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
