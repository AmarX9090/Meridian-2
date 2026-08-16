from http.server import BaseHTTPRequestHandler
import json
import os
import urllib.request
import urllib.error

MODEL = "gemini-flash-latest"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def build_prompt(mode, place, extra):
    name = place.get("name", "this place")
    country = place.get("country", "")
    region = place.get("state", "")
    location_label = ", ".join([p for p in [name, region, country] if p])

    if mode == "overview":
        wiki = (extra or {}).get("wikiExtract") or ""
        return (
            f"Write a compelling, knowledgeable 3-4 sentence overview of {location_label}, "
            f"written for a curious traveler opening a dossier on this place for the first time. "
            f"Sound like a well-traveled, precise guide — no cliches like 'nestled' or 'hidden gem', "
            f"no exclamation points. Ground it in real, specific detail rather than generic praise. "
            f"Reference material if useful (do not quote it directly, write in your own words): {wiki[:800]}\n\n"
            f"Return ONLY the paragraph text, no preamble, no headers, no quotation marks."
        )

    if mode == "weather":
        current = (extra or {}).get("current", "")
        forecast = (extra or {}).get("forecast", "")
        return (
            f"Given this weather for {location_label} — current: {current}; next days: {forecast} — "
            f"write ONE short, practical sentence of advice for someone visiting this week "
            f"(what to pack, what to expect, whether it's a good week to be outdoors). "
            f"Sound calm and specific, not chipper. Return ONLY that one sentence, no quotation marks."
        )

    if mode == "trip":
        return (
            f"Create a realistic 3-day trip itinerary for {location_label}, for a first-time visitor "
            f"who likes a mix of major sights and local, less touristy spots. "
            f"Respond with ONLY valid JSON (no markdown fences, no commentary) in exactly this shape:\n"
            f'{{"intro": "one or two sentence intro to the trip", "days": [ '
            f'{{"title": "short day title", "stops": [ '
            f'{{"time": "Morning", "name": "place name", "desc": "one sentence on what to do there and why"}} '
            f"] }} ] }}\n"
            f"Include 3 days, each with 3-4 stops with realistic times of day (Morning, Midday, Afternoon, Evening). "
            f"Use only real, plausible places for {location_label}. Return raw JSON only."
        )

    if mode == "food":
        return (
            f"List 5 local dishes or drinks someone should try in {location_label}. "
            f"Respond with ONLY valid JSON (no markdown fences, no commentary) as an array in exactly this shape:\n"
            f'[ {{"name": "dish name", "desc": "one sentence on what it is and why it is worth trying"}} ]\n'
            f"Use real, specific local dishes, not generic descriptions. Return raw JSON only."
        )

    return f"Write one helpful sentence about {location_label}."


class handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length)
            payload = json.loads(raw or b"{}")
        except Exception:
            self.send_response(400)
            self._cors()
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Invalid request body"}).encode())
            return

        mode = payload.get("mode", "overview")
        place = payload.get("place", {})
        extra = payload.get("extra", {})

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            self.send_response(500)
            self._cors()
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Server is missing GEMINI_API_KEY"}).encode())
            return

        prompt = build_prompt(mode, place, extra)

        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 1200, "temperature": 0.8}
        }).encode()

        req = urllib.request.Request(
            f"{API_URL}?key={api_key}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(req, timeout=28) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="ignore")
            self.send_response(502)
            self._cors()
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"Gemini API error: {err_body[:300]}"}).encode())
            return
        except Exception as e:
            self.send_response(500)
            self._cors()
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())
            return

        try:
            candidates = result.get("candidates", [])
            parts = candidates[0]["content"]["parts"] if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            text = ""

        if not text:
            block_reason = result.get("promptFeedback", {}).get("blockReason")
            self.send_response(502)
            self._cors()
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"Gemini returned no text{' (' + block_reason + ')' if block_reason else ''}"}).encode())
            return

        # Strip accidental markdown code fences if the model added them
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()

        self.send_response(200)
        self._cors()
        self.end_headers()
        self.wfile.write(json.dumps({"text": text}).encode())
