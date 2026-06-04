Uruchamianie:

1. URUCHOM INFRASTRUKTURĘ (Docker)
docker compose up -d

2. URUCHOM WEAVIATE (vector DB)
http://localhost:8080/v1/meta

3. WSTAW DANE (INGEST)
python ingest_data.py

4. URUCHOM API (CHATBOT)
python serve.py

5. URUCHOM FRONTEND
cd frontend
python -m http.server 5500

6. Wejdź:
http://localhost:5500