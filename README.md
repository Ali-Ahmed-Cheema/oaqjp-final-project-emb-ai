# Final project

This repository contains the IBM Skills Network final project: an emotion
detector powered by the IBM Watson Natural Language Processing Emotion
Prediction API.

## Run locally

1. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Start the Flask application with `python server.py`.
3. Open `http://127.0.0.1:5000` and submit text for analysis.

The API endpoint used by the detector is the Watson Emotion Prediction service
provided for this project. Network access to that service is required for live
emotion predictions.

## Tests and static analysis

Run the unit tests with `python -m unittest -v`.

Run static analysis on the Flask server with
`python -m pylint server.py`.

The `evidence` directory contains source snapshots and actual validation
outputs. Deployment screenshots are added only when captured from a genuine
running application.
