# app.py
# NYC Subway AI Pathfinding Web App (Streamlit)

from pathlib import Path
import pickle
from datetime import time

import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st

# ---------- CONFIG ----------

DATA_DIR = Path("data")

st.set_page_config(
    page_title="NYC Subway AI Route Finder",
    page_icon="🚇",
    layout="wide",
)


# ---------- LOADING FUNCTIONS (CACHED) ----------

@st.cache_resource
def load_graph_and_model():
    # Load stations
    stations = pd.read_csv(DATA_DIR / "stations.csv")

    # Load graph
    with open(DATA_DIR / "nyc_subway_graph_main.gpickle", "rb") as f:
        G_main = pickle.load(f)

    # Load model bundle
    with open(DATA_DIR / "segment_time_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    station_to_idx = bundle["station_to_idx"]
    route_to_idx = bundle["route_to_idx"]
    edge_to_route = bundle["edge_to_route"]
    feature_cols = bundle["feature_cols"]

    # Keep only stations that exist in G_main
    stations_in_graph = stations[stations["station_id"].isin(G_main.nodes)].copy()
    # Label for dropdowns: "Name (station_id)"
    stations_in_graph["label"] = (
        stations_in_graph["station_name"] + " (" + stations_in_graph["station_id"].astype(str) + ")"
    )

    return G_main, stations_in_graph, model, station_to_idx, route_to_idx, edge_to_route


# ---------- PATHFINDING & ML HELPERS ----------

def shortest_time_path(G, source_station_id: str, target_station_id: str):
    """
    Shortest path by static schedule mean_travel_sec.
    """
    path = nx.shortest_path(
        G,
        source=source_station_id,
        target=target_station_id,
        weight="mean_travel_sec",
        method="dijkstra",
    )

    total_sec = 0.0
    segments_info = []
    for u, v in zip(path[:-1], path[1:]):
        seg_sec = G[u][v]["mean_travel_sec"]
        total_sec += seg_sec
        segments_info.append((u, v, seg_sec))

    return path, total_sec, segments_info


def predict_path_time_ml(
    path,
    departure_hour: int,
    model,
    station_to_idx,
    route_to_idx,
    edge_to_route,
    G,
):
    """
    Use trained model to predict travel time for each segment in a path.
    If model info is missing for a segment, fall back to static mean_travel_sec.
    Returns: total_sec, list of per-segment predictions (seconds).
    """
    rows = []
    fallback_indices = []  # indices where we fall back to static

    for idx, (u, v) in enumerate(zip(path[:-1], path[1:])):
        # Get indices for stations (fallback to 0 if not found)
        from_idx = station_to_idx.get(str(u))
        to_idx = station_to_idx.get(str(v))

        # Get route id for this edge
        route_id = edge_to_route.get((u, v)) or edge_to_route.get((str(u), str(v)))

        if (from_idx is None) or (to_idx is None) or (route_id is None):
            # Mark this index for fallback
            rows.append([0, 0, 0, departure_hour])
            fallback_indices.append(idx)
        else:
            route_idx = route_to_idx.get(str(route_id), 0)
            rows.append([from_idx, to_idx, route_idx, departure_hour])

    X = np.array(rows)

    # Model predictions (seconds)
    preds = model.predict(X)

    # Apply fallback where needed (use static edge mean_travel_sec)
    for idx in fallback_indices:
        u = path[idx]
        v = path[idx + 1]
        preds[idx] = G[u][v]["mean_travel_sec"]

    total_sec = float(preds.sum())
    return total_sec, preds


# ---------- STREAMLIT UI ----------

def main():
    st.title("🚇 NYC Subway AI Route Finder")
    st.caption(
        "Graph-based shortest paths + ML travel-time estimates from GTFS data. "
        "Built in Python for MTA-style routing experiments."
    )

    G_main, stations_in_graph, model, station_to_idx, route_to_idx, edge_to_route = load_graph_and_model()

    # --- Sidebar configuration ---
    st.sidebar.header("Route Settings")

    # Origin dropdown
    origin_label = st.sidebar.selectbox(
        "From station",
        options=stations_in_graph["label"].sort_values().tolist(),
        index=0,
    )

    # Destination dropdown
    dest_label = st.sidebar.selectbox(
        "To station",
        options=stations_in_graph["label"].sort_values().tolist(),
        index=10 if len(stations_in_graph) > 10 else 0,
    )

    # Extract station_ids from "Name (station_id)"
    origin_row = stations_in_graph[stations_in_graph["label"] == origin_label].iloc[0]
    dest_row = stations_in_graph[stations_in_graph["label"] == dest_label].iloc[0]

    origin_id = origin_row["station_id"]
    dest_id = dest_row["station_id"]

    # Departure time (only hour matters for our model)
    dep_time = st.sidebar.time_input("Departure time", value=time(9, 0))  # default 09:00
    dep_hour = dep_time.hour

    st.sidebar.markdown("---")
    st.sidebar.write(f"**Selected origin:** {origin_row['station_name']} ({origin_id})")
    st.sidebar.write(f"**Selected destination:** {dest_row['station_name']} ({dest_id})")
    st.sidebar.write(f"**Departure hour for ML model:** {dep_hour:02d}:00")

    # --- Main panel buttons ---
    col1, col2 = st.columns([1, 3])

    with col1:
        find_button = st.button("🔍 Find Route")

    if not find_button:
        st.info("Select your origin, destination, and departure time, then click **Find Route**.")
        return

    # --- Compute route ---
    with st.spinner("Computing route and ML prediction..."):
        try:
            path, static_total_sec, segments_info = shortest_time_path(G_main, origin_id, dest_id)

        except nx.NetworkXNoPath:
            st.error("No path found between these stations in the current graph. Try another pair.")
            return
        except nx.NodeNotFound as e:
            st.error(f"Station not found in graph: {e}")
            return

        # ML prediction
        ml_total_sec, seg_preds = predict_path_time_ml(
            path,
            departure_hour=dep_hour,
            model=model,
            station_to_idx=station_to_idx,
            route_to_idx=route_to_idx,
            edge_to_route=edge_to_route,
            G=G_main,
        )

    # --- Summary metrics ---
    st.subheader("Route Summary")

    colA, colB, colC = st.columns(3)
    with colA:
        st.metric("Static schedule time", f"{static_total_sec/60:.1f} min")
    with colB:
        st.metric("ML-predicted time", f"{ml_total_sec/60:.1f} min")
    with colC:
        diff_min = (ml_total_sec - static_total_sec) / 60.0
        sign = "+" if diff_min >= 0 else ""
        st.metric("ML - Static (min)", f"{sign}{diff_min:.1f}")

    # --- Detailed segments table ---
    st.subheader("Segment Details")

    rows = []
    for i, (u, v, static_sec) in enumerate(segments_info):
        ml_sec = float(seg_preds[i])
        rows.append(
            {
                "from_station_id": u,
                "from_name": G_main.nodes[u]["name"],
                "to_station_id": v,
                "to_name": G_main.nodes[v]["name"],
                "static_time_min": static_sec / 60.0,
                "ml_time_min": ml_sec / 60.0,
            }
        )

    df_segments = pd.DataFrame(rows)

    st.dataframe(
        df_segments[
            ["from_name", "to_name", "static_time_min", "ml_time_min"]
        ].style.format({"static_time_min": "{:.2f}", "ml_time_min": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    # --- Simple visualization: cumulative times ---
    st.subheader("Cumulative Travel Time Along Route")

    df_segments["segment_index"] = np.arange(len(df_segments)) + 1
    df_segments["static_cum_min"] = df_segments["static_time_min"].cumsum()
    df_segments["ml_cum_min"] = df_segments["ml_time_min"].cumsum()

    st.line_chart(
        df_segments.set_index("segment_index")[["static_cum_min", "ml_cum_min"]],
        height=300,
    )

    # --- Show list of stations in order ---
    st.subheader("Stations on this route")

    station_names = [G_main.nodes[sid]["name"] for sid in path]
    st.write(" → ".join(station_names))


if __name__ == "__main__":
    main()
