import http.server
import socketserver
import os
import sys

# Render and Heroku inject PORT automatically — must use it exactly
PORT = int(os.environ.get("PORT", 8000))

# Detect cloud vs local environment
IS_LOCAL = os.environ.get("RENDER") is None and os.environ.get("DYNO") is None

# Absolute path to the web directory
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

print(f"Starting DigitVision AI server...")
print(f"PORT = {PORT}")
print(f"WEB_DIR = {WEB_DIR}")
print(f"WEB_DIR exists = {os.path.exists(WEB_DIR)}")
sys.stdout.flush()

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def log_message(self, format, *args):
        # Print requests to stdout so they appear in Render logs
        print(f"[{self.address_string()}] {format % args}")
        sys.stdout.flush()

def start_server():
    if not os.path.exists(WEB_DIR):
        print(f"FATAL: web/ directory not found at: {WEB_DIR}")
        print("Make sure the web/ folder is committed to your Git repository.")
        sys.exit(1)

    # ThreadingTCPServer handles concurrent requests better than TCPServer
    socketserver.TCPServer.allow_reuse_address = True
    try:
        with socketserver.ThreadingTCPServer(("0.0.0.0", PORT), CustomHandler) as httpd:
            print(f"\n{'='*50}")
            print(f" DigitVision AI is LIVE!")
            print(f" Listening on 0.0.0.0:{PORT}")
            if IS_LOCAL:
                print(f" Open: http://localhost:{PORT}")
            print(f"{'='*50}\n")
            sys.stdout.flush()

            # Only open browser in local dev
            if IS_LOCAL:
                try:
                    import webbrowser
                    webbrowser.open(f"http://localhost:{PORT}")
                except Exception:
                    pass

            httpd.serve_forever()

    except OSError as e:
        print(f"FATAL: Could not start server — {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nServer stopped.")

if __name__ == "__main__":
    start_server()
