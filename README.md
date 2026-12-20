# Multi-Sport Forecast Lab — Web App (v2.0)

A responsive browser-based version of the Multi-Sport Forecast Lab. Streamlit provides a mobile-friendly layout, so the same app can be opened on desktop, tablet, or phone without maintaining separate iOS/Android apps.

## Deploy it online with Streamlit Community Cloud

1. Create a GitHub account if you do not already have one.
2. Create a new **private** GitHub repository (recommended while the project is in development).
3. Upload `app.py`, `requirements.txt`, and this `README.md` to the repository.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Select **Create app**, choose your repository and branch, and set the main file path to `app.py`.
6. Deploy. Streamlit will install the packages from `requirements.txt` and provide a web address.
7. Open that address on your phone and use your browser's **Add to Home screen** option if you want an app-like shortcut.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Data inputs

The app currently needs a historical results CSV to train its sport-specific models and a verified player availability CSV for injury review. See the **Data requirements** tab inside the app for the exact columns.

## Important limitations

- This is a non-wagering sports research application. It has no bookmaker integration, betting odds, bet-slip generation, account access, or bet placement.
- Public fixture retrieval depends on ESPN's public scoreboard endpoints and may be incomplete or unavailable.
- Injury and availability data must be supplied from a verified source; the app does not automatically retrieve a comprehensive injury feed.
- The current models estimate home-win probabilities only. Other markets need separate labelled datasets and dedicated models.
- Do not upload personal, confidential, or restricted information to a public deployment.
- A hosted app may be publicly reachable depending on the hosting and repository settings. Review access and privacy settings before deployment.
