# Streamlit Application

Run from the repository root:

```bash
streamlit run app/streamlit_app.py
```

The active application is the header-fixed version of the six-class EfficientNetB0 visual-screening interface. It expects the model, class names, threshold and metadata under `app/artifacts/`.

The app displays visual screening estimates only. It does not chemically verify polymer identity.
