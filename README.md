# Image Text Analyzer with Agentic Orchestration

## Overview

This project implements an **intelligent agentic orchestration system** that analyzes images containing text, extracts the text using OCR (Optical Character Recognition), translates it to English if needed, and sends the result via email. The system uses **Model Context Protocol (MCP)** for tool orchestration and **Google's Gemini 2.0 Flash** as the reasoning LLM.

### Key Features

- **🤖 Agentic Workflow**: LLM-driven orchestration with step-by-step reasoning
- **📷 OCR Processing**: Extract text from images using Tesseract OCR
- **🌍 Multi-language Support**: Automatic language detection and translation
- **📧 Email Delivery**: Send results via Gmail SMTP
- **🔄 Iterative Reasoning**: Self-verification and error handling
- **⚙️ MCP Integration**: Standardized tool calling protocol

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│         orchestration_image_analyzer.py             │
│                                                     │
│  ┌──────────────────────────────────────────────┐  │
│  │         Gemini 2.0 Flash (LLM)              │  │
│  │  - Reasoning & Decision Making              │  │
│  │  - Tool Selection & Orchestration           │  │
│  └──────────────────────────────────────────────┘  │
│                      ↓                              │
│  ┌──────────────────────────────────────────────┐  │
│  │         MCP Client Session                  │  │
│  │  - Tool Discovery                           │  │
│  │  - Function Call Parsing                    │  │
│  │  - State Management                         │  │
│  └──────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
                       ↓
┌─────────────────────────────────────────────────────┐
│                   tool.py                           │
│           (MCP Server - FastMCP)                    │
│                                                     │
│  ┌──────────────────┐  ┌──────────────────┐        │
│  │  OCR Tools       │  │ Translation      │        │
│  │  - ocr_image     │  │ - detect_lang    │        │
│  │  - ocr_w_conf    │  │ - translate_text │        │
│  └──────────────────┘  └──────────────────┘        │
│                                                     │
│  ┌──────────────────┐  ┌──────────────────┐        │
│  │  Email Tool      │  │ Utility Tools    │        │
│  │  - send_email    │  │ - summarize      │        │
│  └──────────────────┘  └──────────────────┘        │
└─────────────────────────────────────────────────────┘
```

---

## Workflow

The system follows a structured 5-step workflow with LLM-driven reasoning:

1. **OCR Extraction** → Read text from the provided image
2. **Verification** → Validate OCR output is complete and coherent
3. **Translation** → Convert text to English (if not already English)
4. **Verification** → Validate translation accuracy
5. **Email Delivery** → Send verified translation to specified recipient

---

## Prerequisites

### System Requirements

- **Python**: 3.8 or higher
- **Tesseract OCR**: Must be installed on your system
  - Windows: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
  - macOS: `brew install tesseract`
  - Linux: `sudo apt-get install tesseract-ocr`

### API Keys & Credentials

1. **Google Gemini API Key**
   - Get from [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key)
   
2. **Gmail App Password** (for email functionality)
   - Enable 2-factor authentication on your Gmail account
   - Generate app password: [Google Account Security](https://myaccount.google.com/security)

---

## Installation

### 1. Clone/Download the Project

```bash
cd Assignment5
```

### 2. Install Python Dependencies

```bash
pip install -r ../requirements.txt
```

Required packages:
- `fastmcp>=2.12.3` - MCP server framework
- `mcp>=1.12.4` - MCP client library
- `google-generativeai` - Gemini LLM client
- `pytesseract==0.3.13` - OCR wrapper
- `Pillow>=11.0.0` - Image processing
- `deep-translator==1.10.1` - Translation service
- `langdetect` - Language detection
- `python-dotenv` - Environment variable management

### 3. Configure Environment Variables

Create a `.env` file in the `Assignment5` directory:

```env
# Required: Google Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here

# Required: Gmail credentials for sending emails
GMAIL_ADDRESS=your_email@gmail.com
GMAIL_APP_PASSWORD=your_16_char_app_password

# Optional: Default email settings
RESULT_EMAIL_SUBJECT=Image Text Analysis Result
```

**Important**: Never commit your `.env` file to version control!

---

## Usage

### Running the Orchestrator

```bash
python orchestration_image_analyzer.py
```

### Interactive Prompts

When you run the script, you'll be prompted for:

1. **Recipient Email**: Enter the email address to receive results
   - Press Enter to use default from `.env`
   
2. **Image Path**: Provide the path to the image file
   - Example: `./spanish_sample.png`
   - Example: `./wiki_sample.png`

### Example Session

```
Enter recipient email for results (leave blank to use default from env or fallback): user@example.com
Using provided recipient: user@example.com

Enter local image path to analyze (e.g. ./input.png): ./spanish_sample.png

Starting main execution...
Retrieved 9 tools
Starting iteration loop...

--- Iteration 1 ---
LLM Response: FUNCTION_CALL: ocr_image|./spanish_sample.png|eng+spa
Executing FUNCTION_CALL: ocr_image with params ['./spanish_sample.png', 'eng+spa']

--- Iteration 2 ---
LLM Response: REASONING: TAG=Verification; NOTE=OCR output appears complete
FUNCTION_CALL: translate_text|Hola Mundo|en

--- Iteration 3 ---
LLM Response: REASONING: TAG=Email; NOTE=Translation verified
FUNCTION_CALL: send_email|user@example.com|Image OCR Result|Hello World

=== WORKFLOW COMPLETED: Email dispatched (body captured result). ===
```

---

## Code Structure

### `orchestration_image_analyzer.py` (Main Orchestrator)

**Key Components**:

1. **LLM Configuration**
   - Uses Gemini 2.0 Flash for reasoning
   - 15-second timeout per LLM call
   - Maximum 5 iterations per workflow

2. **System Prompt**
   - Defines the 5-step workflow
   - Enforces structured output format
   - Includes verification requirements

3. **Response Parsing**
   - Handles `FUNCTION_CALL:` lines
   - Handles `REASONING:` lines (internal checks)
   - Handles `FINAL_ANSWER:` completion

4. **State Management**
   - Tracks iteration history
   - Prevents duplicate function calls
   - Maintains context across iterations

### `tool.py` (MCP Server)

**Available Tools**:

| Tool | Parameters | Description |
|------|------------|-------------|
| `ocr_image` | `image_path`, `languages` | Extract text from image |
| `ocr_with_confidence` | `image_path`, `languages` | OCR with confidence scores |
| `detect_language` | `text` | Detect language of text |
| `translate_text` | `text`, `dest` | Translate to target language |
| `send_email` | `to`, `subject`, `body` | Send email via Gmail SMTP |
| `summarize_text` | `text`, `max_length` | Summarize text content |

---

## Test Output & Validation

### Test Case 1: Spanish Text Image

**Input Image**: `spanish_sample.png`  
**Expected Text**: Spanish language content  
**Expected Output**: English translation

**Sample Output**:
```
Iteration 1: OCR extracted Spanish text successfully
Iteration 2: Detected language: 'es' (Spanish)
Iteration 3: Translated text to English
Iteration 4: Verification passed
Iteration 5: Email sent with translation

Email Body:
"Hello, this is a sample Spanish text that has been translated to English."
```

### Test Case 2: Wikipedia Screenshot

**Input Image**: `wiki_sample.png`  
**Expected Text**: English Wikipedia article  
**Expected Output**: English text (no translation needed)

**Sample Output**:
```
Iteration 1: OCR extracted English text
Iteration 2: Detected language: 'en' (English)
Iteration 3: Translation skipped (already English)
Iteration 4: Email sent with original text

Email Body:
"Wikipedia is a free online encyclopedia, created and edited by volunteers..."
```

### Validation Criteria

The prompt in `prompt_of_prompts.md` evaluates this system on:

✅ **Explicit Reasoning Instructions**: System prompt requires step-by-step reasoning  
✅ **Structured Output Format**: Enforces `FUNCTION_CALL:`, `REASONING:`, `FINAL_ANSWER:` format  
✅ **Separation of Reasoning and Tools**: Clear distinction between thinking and actions  
✅ **Conversation Loop Support**: Multi-turn iterations with context accumulation  
✅ **Instructional Framing**: Detailed examples and format specifications  
✅ **Internal Self-Checks**: `REASONING:` lines for verification steps  
✅ **Reasoning Type Awareness**: Tagged reasoning (OCR, Verification, Translation, Email)  
✅ **Error Handling**: Prevents duplicate calls, handles timeouts, validates outputs  
✅ **Overall Clarity**: Comprehensive system prompt with strict formatting rules  

---

## Advanced Features

### 1. Timeout Handling

```python
async def generate_with_timeout(client, prompt, timeout=15):
    # Prevents LLM from hanging indefinitely
```

### 2. Duplicate Call Prevention

The system tracks all previous function calls and prevents the LLM from calling the same function with identical inputs.

### 3. Dynamic Argument Handling

```python
# Auto-fills missing email parameters
if func_name == "send_email" and 'to' not in arguments:
    arguments['to'] = RECIPIENT_EMAIL
```

### 4. State Reset

Each run starts with a clean slate to prevent state leakage between executions.

---

## Troubleshooting

### Common Issues

**1. Tesseract Not Found**
```
Error: TesseractNotFoundError
Solution: Install Tesseract OCR and add to PATH
```

**2. Gmail Authentication Failed**
```
Error: 535 Authentication failed
Solution: 
- Enable 2FA on Gmail
- Generate app-specific password
- Use app password (not regular password)
```

**3. No Text Detected**
```
Result: [NO_TEXT_DETECTED]
Solution:
- Check image quality/resolution
- Ensure text is readable
- Try different language codes (eng, spa, fra, etc.)
```

**4. LLM Timeout**
```
Error: LLM generation timed out!
Solution:
- Check internet connection
- Verify GEMINI_API_KEY is valid
- Increase timeout in generate_with_timeout()
```

---

## Sample Images

The project includes sample test images:

- **`spanish_sample.png`**: Spanish language text for translation testing
- **`wiki_sample.png`**: English Wikipedia content for OCR testing
- **`dream_big.jpg`**: Inspirational quote for general testing

---

## Project Context

This project is **Assignment 5** for an advanced AI/ML upskilling course focusing on:

- **Agentic AI Systems**: LLMs that can reason and use tools
- **Model Context Protocol (MCP)**: Standardized tool-calling interface
- **Prompt Engineering**: Structured prompts for reliable LLM behavior
- **Orchestration Patterns**: Multi-step workflows with verification

---

## Future Enhancements

- [ ] Support for PDF OCR (multi-page documents)
- [ ] Batch image processing
- [ ] Custom translation models (beyond Google Translate)
- [ ] Support for more email providers (SendGrid, Mailgun)
- [ ] Web UI for interactive image upload
- [ ] Confidence-based retry logic for low-quality OCR
- [ ] Database storage for workflow history

---

## License

This project is for educational purposes as part of the EAGV2 upskilling program.

---

## Author

Rushreeta Roy  
**Repository**: [jobgenie-chrome-extension](https://github.com/RoyRushreeta/jobgenie-chrome-extension)  
**Course**: Enterprise AI & Generative AI V2 (EAGV2)

---

## Acknowledgments

- **Google Gemini**: LLM reasoning engine
- **Tesseract OCR**: Open-source OCR engine
- **Model Context Protocol**: Anthropic's standardized tool interface
- **FastMCP**: Simplified MCP server framework

---

## Quick Reference

### Environment Variables
```env
GEMINI_API_KEY=<required>
GMAIL_ADDRESS=<required>
GMAIL_APP_PASSWORD=<required>
RESULT_EMAIL_SUBJECT=<optional>
```

### Run Command
```bash
python orchestration_image_analyzer.py
```

### Test Command
```bash
# Test with Spanish sample
python orchestration_image_analyzer.py
# Enter: your@email.com
# Enter: ./spanish_sample.png

# Test with Wikipedia sample
python orchestration_image_analyzer.py
# Enter: your@email.com
# Enter: ./wiki_sample.png
```

---

## Support

For issues or questions about this assignment:
1. Check the troubleshooting section above
2. Review the code comments in `orchestration_image_analyzer.py`
3. Verify all dependencies are installed correctly
4. Ensure `.env` file is properly configured

---

**Last Updated**: October 8, 2025  
**Version**: 1.0.0
