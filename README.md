# Flask application

## Set up

Create and activate the virtual environment from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python app.py
```

The application runs with Waitress, a production WSGI server. Open
<http://127.0.0.1:5000/>.

Add route handlers in `routes.py`.
