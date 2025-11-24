# NYC-Subway-AI-Route-Optimizer
AI-powered NYC Subway route planner using GTFS data, graph algorithms, ML-based travel-time prediction, and a modern interactive Streamlit app.

🚇 NYC Subway AI Route Optimizer

Intelligent pathfinding + delay-aware ML predictions built from NYC GTFS data

📌 Overview

The NYC Subway AI Route Optimizer is an end-to-end AI + Graph + Data Engineering project that computes subway routes using real GTFS data and predicts travel time using machine learning.

It provides two modes:

🚀 Fastest Route — Minimizes scheduled travel time

🛡️ Most Reliable Route — Minimizes a custom reliability metric:
mean_travel_sec + 2 × std_travel_sec

A modern Streamlit web app lets users explore the network, compare predictions, and visualize cumulative delays along the route.

✨ Key Features
🔹 1. GTFS Data Ingestion

Parsed stops.txt, stop_times.txt, trips.txt, and routes.txt

Built station-level dataset from stop/platform metadata

Generated segment travel times from consecutive stop sequences

🔹 2. Graph Construction (NetworkX)

Modeled the NYC subway as a directed weighted graph

Nodes = stations

Edges = scheduled segments (mean + std travel time)

Added reliability weight to penalize high-variance segments

🔹 3. Machine Learning Travel-Time Prediction

Trained RandomForestRegressor on segment-level features:

From station ID (encoded)

To station ID (encoded)

Route ID (encoded)

Hour of day

Predicts per-segment travel time + cumulative route time

Falls back to static time when data unavailable

🔹 4. Interactive Streamlit Web App

Beautiful modern UI with dark-glass theme

Background subway/NYC visuals

Sidebar with_station selectors + departure time

Fastest vs Most Reliable route toggle

Full segment breakdown with ML vs static comparison

Cumulative delay visualization chart

Station-by-station route listing

🧠 Architecture Diagram
GTFS Data  →  ETL Notebook  →  Graph Builder  →  ML Model (RF)
                              |                 |
                              ↓                 ↓
                         nyc_subway_graph     segment_time_model.pkl
                                      \        /
                                       \      /
                                        → Streamlit App

🗂️ Project Structure
NYC-Subway-AI/
│
├── data/
│   ├── stations.csv
│   ├── segments_ml.csv
│   ├── segment_time_model.pkl
│   ├── nyc_subway_graph_main.gpickle
│
├── 01_data_and_graph.ipynb
├── 02_ml_segment_time.ipynb
├── 03_route_with_ml.ipynb
├── app.py
├── README.md
└── requirements.txt

🚀 How to Run Locally
1️⃣ Install dependencies
pip install -r requirements.txt


Or manually:

pip install streamlit pandas numpy scikit-learn networkx

2️⃣ Launch the Streamlit app
streamlit run app.py

3️⃣ Browser will open at:
http://localhost:8501

🧪 Model Training

Open the notebook:

02_ml_segment_time.ipynb


This notebook:

Loads segments_ml.csv

Encodes stations/routes

Extracts temporal features

Trains RandomForestRegressor

Saves the model → segment_time_model.pkl

Hyperparameters are fully configurable.

📈 Web App Screenshots

<img width="1116" height="430" alt="image" src="https://github.com/user-attachments/assets/7b8cd115-b884-4e99-bb6d-8942130ec8b0" />
<img width="384" height="698" alt="image" src="https://github.com/user-attachments/assets/dda76c21-c25a-4095-a687-54e61454786f" />
<img width="1374" height="514" alt="image" src="https://github.com/user-attachments/assets/cb2c3dcc-aa6b-45dc-b75b-6d613eb290bd" />
<img width="1397" height="616" alt="image" src="https://github.com/user-attachments/assets/3b817d83-6c51-4b21-b639-7bbe648db938" />

🔮 Future Improvements

Add real-time MTA feed for delay prediction

Use LSTM/Temporal models for multi-step delay forecasting

Add map visualization via Folium or Deck.GL

Multi-objective routing (speed, reliability, crowding)

Export routes as GTFS-RT-style feed

🤝 Contributions

Pull requests and issue reports are welcome!
Feel free to fork the project and extend it.

📝 License

MIT License. You are free to modify and use this project.

👤 Author

DIVYANSH SINGH
AI/ML Engineer • Data Science Enthusiast
NYC Transit Optimization Project
