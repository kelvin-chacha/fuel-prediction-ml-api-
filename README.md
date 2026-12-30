# Fuel Consumption Prediction ML API

Mfumo wa Machine Learning (Stacking Regressor) uliounganishwa na FastAPI kwa ajili ya kutabiri matumizi ya mafuta (Lita) na gharama za safari kulingana na umbali, uzito wa mzigo, mwendokasi, na aina ya barabara.

## Jinsi ya Kuendesha Mradi (Setup)

1. Tengeneza na uwashe virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Pakua maktaba zinazohitajika:
   ```bash
   pip install -r requirements.txt
   ```

3. Washa API Server:
   ```bash
   uvicorn api:app --reload
   ```

4. Fungua browser na utembelee `http://127.0.0` kujaribu API.
