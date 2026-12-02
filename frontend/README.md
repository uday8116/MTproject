# RareGenXAI front end for MTproject

React + Vite front end (layout, navigation and components taken from the author's RareGenXAI repository), wired to
this project's model through `api/server.py`.

```bash
# terminal 1 (repository root)
source .venv/bin/activate
pip install -r requirements-ui.txt
uvicorn api.server:app --host 127.0.0.1 --port 8000

# terminal 2
cd frontend && npm install && npm run dev      # open http://127.0.0.1:5173
```

All accuracy figures on the pages are read from `results/*.csv` through `/api/v1/evaluation`.
Research prototype only; not a medical device.
