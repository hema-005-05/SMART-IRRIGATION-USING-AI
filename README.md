# 🌱 Smart Irrigation System using AI
**Subject:** AI and Resources  
One dataset, three algorithms — **Kalman Filter, Hidden Markov Model (HMM), Dynamic Bayesian Network (DBN)** — compared on soil-moisture estimation and the irrigation decision, with a Streamlit interface.

## Project structure
```
Smart_Irrigation_AI/
├── app.py                 # Streamlit interface
├── main.py                # command-line pipeline (graphs + CSVs)
├── generate_dataset.py    # creates the 50,000-row dataset
├── requirements.txt
├── data/irrigation_dataset.csv
├── outputs/               # results: CSVs + PNG graphs
└── src/
    ├── kalman_filter.py   # sensor-noise filtering with weather/irrigation control input
    ├── hmm_model.py       # hidden Dry / Normal / Wet conditions
    ├── dbn_model.py       # temporal Bayesian network -> irrigation probability
    ├── evaluation.py      # MAE, RMSE, R2, accuracy, precision, recall, F1
    ├── pipeline.py        # shared train/test pipeline
    └── visualization.py
```

## Run (VS Code)
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py                 # results -> outputs/
streamlit run app.py           # interface at http://localhost:8501
```

## Dataset (simulated, 50,000 rows, every 15 minutes)
`timestamp, air_temperature, humidity, rainfall, solar_radiation, irrigation (valve 0/1), soil_moisture_reference (true), soil_moisture_measured (noisy sensor)`
Soil moisture falls with evapotranspiration (solar, heat, dry air), rises with rain and irrigation. The sensor adds noise and occasional spikes.
To use real data, upload a CSV with the same column names in the app (or replace `data/irrigation_dataset.csv`).

## How each algorithm is used
| Algorithm | Purpose | Learns from training data only |
|---|---|---|
| Kalman Filter | Predict moisture from weather + irrigation, correct with sensor | control weights B, noise Q and R |
| HMM | Hidden moisture conditions (Dry/Normal/Wet) | states, transitions, state means |
| DBN | Probability distribution over moisture bins through time → P(irrigate) | transition + emission tables |

Split: first 80% train, last 20% test (time-ordered, no shuffling, no leakage). Irrigation needed = moisture < dry threshold (30%).

## Push to GitHub
```bash
git init
git add .
git commit -m "Smart irrigation AI: Kalman, HMM, DBN with Streamlit UI"
git branch -M main
git remote add origin https://github.com/<your-username>/smart-irrigation-ai.git
git push -u origin main
```
Create the empty repository on github.com first (no README/license), then run the commands.
