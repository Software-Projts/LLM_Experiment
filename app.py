from flask import Flask
from waitress import create_server

from routes import routes

app = Flask(__name__)
app.register_blueprint(routes)


if __name__ == "__main__":
    host = "127.0.0.1"
    server = create_server(app, host=host, port=5000)
    print(f"Serving on http://{host}:{server.effective_port}/", flush=True)
    server.run()
