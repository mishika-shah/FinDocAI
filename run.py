"""Start FinDocAI:  python run.py"""
import argparse
import logging
import threading
import webbrowser

from backend.app import create_app


def main():
    parser = argparse.ArgumentParser(description="FinDocAI local server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    url = "http://127.0.0.1:%d" % args.port
    print("\n  FinDocAI is running at %s\n  Press Ctrl+C to stop.\n" % url)
    if not args.no_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    create_app().run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
