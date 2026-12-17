# Royal Hope Hospital bed capacity planner

This coursework demonstration helps a hospital duty manager decide when to review temporary staffed capacity.

1. Open **Plan tomorrow** and enter the number of staffed beds.
2. Move the slider to see what happens if more beds are needed.
3. Check the projected occupancy and the number of additional staffed beds needed to reach 95% occupancy or below.
4. Open **How well did it work?** to see how often the alert spotted high-pressure days in the test period.

The hosted app asks you to upload the lecturer’s `Royal_Hope_Hospital_Daily_Sitrep.csv`. The dashboard calculates the figures from that file during your session. For local use, place the CSV beside `app.py` to load it automatically. The forecast refers to the day after the latest record in the dataset.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy from GitHub

In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from this repository, select the branch containing these files and enter `app.py` as the entry point. Streamlit hosts the Python application and GitHub stores the source. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

This application and its banner were developed with OpenAI assistance for an MSc coursework demonstration.
