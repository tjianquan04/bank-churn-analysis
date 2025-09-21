import os
import subprocess
from flask import Flask

app = Flask(__name__)

@app.route('/')
def home():
    return "Streamlit is running. Go to /streamlit/"

if __name__ == "__main__":
    streamlit_port = 8501

    # Run Streamlit in background
    subprocess.Popen([
        "streamlit", "run", "app.py",  # 👈 this points to your app.py
        "--server.port", str(streamlit_port),
        "--server.address", "0.0.0.0"
    ])

    # Run Flask on EB's port
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
