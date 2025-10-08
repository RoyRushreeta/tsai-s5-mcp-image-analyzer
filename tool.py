# basic import
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.prompts import base
from mcp.types import TextContent
from mcp import types
from PIL import Image as PILImage
import math
import sys
import time
import os
from dotenv import load_dotenv
from langdetect import detect, DetectorFactory
import re
import unicodedata

# OCR & translation libraries
try:
    import pytesseract
except Exception as e:
    pytesseract = None
    print("Warning: pytesseract not installed or Tesseract binary not found. Install pytesseract and Tesseract OCR binary.")

try:
    from deep_translator import GoogleTranslator
except Exception as e:
    GoogleTranslator = None
    print("Warning: deep_translator not installed. Run 'pip install deep-translator' to enable translation features.")

# Load environment variables (for SENDGRID_API_KEY, etc.)
load_dotenv()

# instantiate an MCP server client
mcp = FastMCP("ImageTextAnalyzer")

# -----------------------
# OCR & Translation Tools
# -----------------------

@mcp.tool()
def ocr_image(image_path: str, languages: str = "eng+spa") -> str:
    """
    Perform OCR on a local image path and return extracted text as a clean string.
    Removes newlines and unnecessary whitespace but preserves accented characters.
    """
    print(f"CALLED: ocr_image(image_path={image_path}, languages={languages})")
    if pytesseract is None:
        return "ERROR: pytesseract not available on server."

    try:
        # Open image with PIL
        img = PILImage.open(image_path)

        # Perform OCR with specified languages
        text = pytesseract.image_to_string(img, lang=languages)

        # Clean text: remove newlines, excessive spaces, but preserve accents
        text = " ".join(text.split()).strip()
        if not text:
            return "[NO_TEXT_DETECTED]"

        return text
    except Exception as e:
        return f"ERROR: OCR failed: {e}"


@mcp.tool()
def ocr_with_confidence(image_path: str, languages: str = "eng+spa") -> dict:
    """
    Perform OCR and return {'text': str, 'avg_confidence': float}.
    Removes newlines and unnecessary whitespace but preserves accented characters.
    """
    print(f"CALLED: ocr_with_confidence(image_path={image_path}, languages={languages})")
    if pytesseract is None:
        return {"error": "pytesseract not available on server."}

    try:
        img = PILImage.open(image_path)
        data = pytesseract.image_to_data(img, lang=languages, output_type=pytesseract.Output.DICT)

        lines = []
        confidences = []
        n = len(data.get('text', []))
        for i in range(n):
            word = (data['text'][i] or "").strip()
            conf = data['conf'][i]
            try:
                conf_val = float(conf)
            except Exception:
                conf_val = -1.0
            if word:
                lines.append(word)
            if conf_val >= 0:
                confidences.append(conf_val)

        text = " ".join(lines).strip()
        text = " ".join(text.split())  # remove extra whitespace/newlines but keep accents

        avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
        if not text:
            return {"text": "[NO_TEXT_DETECTED]", "avg_confidence": avg_conf}

        return {"text": text, "avg_confidence": round(avg_conf, 2)}

    except Exception as e:
        return {"error": f"Failed OCR with confidence on {image_path}: {e}"}

@mcp.tool()
def detect_language(text: str) -> str:
    """Detect language of the given text and return ISO language code."""
    print("CALLED: detect_language(text: str) -> str:")
    if detect is None:
        return "ERROR: langdetect not available on server."
    try:
        lang_code = detect(text)
        return lang_code
    except Exception as e:
        return f"ERROR: Failed language detection: {e}"


@mcp.tool()
def translate_text(text: str, dest: str = "en") -> str:
    """Translate text to destination language using deep_translator."""
    print("CALLED: translate_text(text: str, dest: str = 'en') -> str:")
    if GoogleTranslator is None:
        return "ERROR: GoogleTranslator not available on server."
    try:
        translated_text = GoogleTranslator(source='auto', target=dest).translate(text)
        return translated_text
    except Exception as e:
        return f"ERROR: Failed translation: {e}"

@mcp.tool()
def summarize_text(text: str, max_length: int = 200) -> str:
    """Lightweight summarizer: truncate to max_length or return first sentence(s)."""
    print("CALLED: summarize_text(text: str, max_length: int = 200) -> str:")
    try:
        if not text:
            return ""
        sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
        if not sentences:
            return text[:max_length].strip()
        summary = ". ".join(sentences[:2])
        if len(summary) > max_length:
            return summary[:max_length].strip()
        return summary.strip() + ("" if summary.endswith(".") else ".")
    except Exception as e:
        return f"ERROR: Failed summarization: {e}"

@mcp.tool()
def create_thumbnail(image_path: str) -> Image:
    """Create a thumbnail from an image"""
    print("CALLED: create_thumbnail(image_path: str) -> Image:")
    try:
        img = PILImage.open(image_path)
        img.thumbnail((100, 100))
        return Image(data=img.tobytes(), format="png")
    except Exception as e:
        return Image(data=b"", format="png")

@mcp.tool()
def strings_to_chars_to_int(string: str) -> list[int]:
    """Return the ASCII values of the characters in a word"""
    print("CALLED: strings_to_chars_to_int(string: str) -> list[int]:")
    return [int(ord(char)) for char in string]

@mcp.tool()
async def send_email(to: str, subject: str, body: str) -> dict:
    """Send an email using Gmail SMTP."""
    try:
        import smtplib
        from email.mime.text import MIMEText
        from email.mime.multipart import MIMEMultipart
    except Exception as e:
        return {"status": "error", "error": f"Failed to import email libraries: {e}"}

    gmail_address = os.getenv("GMAIL_ADDRESS", "").strip().strip('"').strip("'")
    gmail_app_password = os.getenv("GMAIL_APP_PASSWORD", "").strip().strip('"').strip("'")

    if not gmail_address:
        return {"status": "error", "error": "GMAIL_ADDRESS not set in environment"}
    if not gmail_app_password:
        return {"status": "error", "error": "GMAIL_APP_PASSWORD not set in environment"}

    print(f"DEBUG send_email: from={gmail_address}, to={to}")

    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = gmail_address
        msg['To'] = to

        part1 = MIMEText(body, 'plain')
        part2 = MIMEText(f"<pre style='font-family: monospace'>{body}</pre>", 'html')
        msg.attach(part1)
        msg.attach(part2)

        with smtplib.SMTP('smtp.gmail.com', 587) as server:
            server.starttls()
            server.login(gmail_address, gmail_app_password)
            server.send_message(msg)

        return {"status": "success", "message": f"Email sent to {to} from {gmail_address}"}
    except Exception as e:
        return {"status": "error", "error": str(e), "from": gmail_address, "to": to}

@mcp.resource("greeting://{name}")
def get_greeting(name: str) -> str:
    """Get a personalized greeting"""
    print("CALLED: get_greeting(name: str) -> str:")
    return f"Hello, {name}!"

@mcp.prompt()
def analyze_image_prompt(image_path: str) -> str:
    return f"Analyze the image at {image_path} and produce next steps."

if __name__ == "__main__":
    print("STARTING IMAGE TEXT ANALYZER SERVER")
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        mcp.run()
    else:
        mcp.run(transport="stdio")
