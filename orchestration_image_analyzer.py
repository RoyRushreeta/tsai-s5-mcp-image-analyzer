import os
import time
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
import asyncio
from google import genai
from concurrent.futures import TimeoutError

# Load environment variables from .env file
load_dotenv()

# Access your API key and initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# Email configuration (recipient will be prompted at runtime)
RECIPIENT_EMAIL = None  # will be set via input() in main()
RESULT_EMAIL_SUBJECT = os.getenv("RESULT_EMAIL_SUBJECT", "Image Text Analysis Result")

# Global variables
max_iterations = 5
last_response = None
iteration = 0
iteration_response = []
final_answer = None
email_sent = False
IMAGE_PATH = None  # will be set interactively

async def generate_with_timeout(client, prompt, timeout=15):
    """Generate content with a timeout"""
    print("Starting LLM generation...")
    try:
        loop = asyncio.get_event_loop()
        response = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt
                )
            ),
            timeout=timeout
        )
        print("LLM generation completed")
        return response
    except TimeoutError:
        print("LLM generation timed out!")
        raise
    except Exception as e:
        print(f"Error in LLM generation: {e}")
        raise

def reset_state():
    """Reset all global variables to their initial state"""
    global last_response, iteration, iteration_response, final_answer, email_sent, IMAGE_PATH
    last_response = None
    iteration = 0
    iteration_response = []
    final_answer = None
    email_sent = False
    IMAGE_PATH = None

async def main():
    reset_state()
    print("Starting main execution...")
    try:
        # MCP server connection
        server_params = StdioServerParameters(
            command="python",
            args=["tool.py"]
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Get available tools
                tools_result = await session.list_tools()
                tools = tools_result.tools
                print(f"Retrieved {len(tools)} tools")

                # Build tools description
                tools_description = []
                for i, tool in enumerate(tools):
                    try:
                        # Get tool properties
                        params = tool.inputSchema
                        desc = getattr(tool, 'description', 'No description available')
                        name = getattr(tool, 'name', f'tool_{i}')

                        # Format the input schema in a more readable way
                        if 'properties' in params:
                            param_details = []
                            for param_name, param_info in params['properties'].items():
                                param_type = param_info.get('type', 'unknown')
                                param_details.append(f"{param_name}: {param_type}")
                            params_str = ', '.join(param_details)
                        else:
                            params_str = 'no parameters'
                        tools_description.append(f"{i+1}. {name}({params_str}) - {desc}")
                    except Exception as e:
                        tools_description.append(f"{i+1}. Error processing tool")

                tools_description = "\n".join(tools_description)

                # Prompt user for recipient email once (interactive)
                global RECIPIENT_EMAIL, IMAGE_PATH
                if RECIPIENT_EMAIL is None:
                    entered = input("Enter recipient email for results (leave blank to use default from env or fallback): ").strip()
                    if not entered:
                        RECIPIENT_EMAIL = (
                            os.getenv("RESULT_RECIPIENT_EMAIL")
                            or os.getenv("RESULT_TO_EMAIL")
                            or os.getenv("SENDGRID_TO_EMAIL")
                            or os.getenv("DEFAULT_RESULT_EMAIL")
                            or "myaddress@gmail.com"
                        )
                        print(f"Using default recipient: {RECIPIENT_EMAIL}")
                    else:
                        RECIPIENT_EMAIL = entered
                        print(f"Using provided recipient: {RECIPIENT_EMAIL}")

                # Ask for image path
                IMAGE_PATH = input("Enter local image path to analyze (e.g. ./input.png): ").strip()
                if not IMAGE_PATH:
                    print("No image path provided. Exiting.")
                    return
                if not os.path.exists(IMAGE_PATH):
                    print(f"WARNING: Provided image path does not exist: {IMAGE_PATH} (server must access this path). Proceeding anyway.")

                # Basic validation (very light)
                if RECIPIENT_EMAIL and "@" not in RECIPIENT_EMAIL:
                    print("WARNING: Provided recipient email may be invalid (missing @). Proceeding anyway.")

                # System prompt
                system_prompt = f"""You are an intelligent orchestrator that must complete this workflow with careful reasoning and verification.

WORKFLOW:
1. Read the text from an image.
2. Verify that OCR output is complete and makes sense.
3. Translate it to English (if not already English).
4. Verify that translation is accurate and coherent.
5. Send the verified translated text by email.

Available tools:
{tools_description}

CRITICAL RULES (READ CAREFULLY):
1. Each assistant response must be EITHER:
   - A single line containing a FUNCTION_CALL, OR
   - Two lines: a single REASONING line followed immediately by a single FUNCTION_CALL line.
   No other line counts are allowed. Do not produce blank lines or extra comments.

2. The FUNCTION_CALL line MUST be exactly this format and contain NOTHING ELSE:
   FUNCTION_CALL: function_name|arg1|arg2|...
   - No tags, no prefixes, no trailing text, and no extra punctuation are allowed on this line.
   - Do NOT place any reasoning, tags, or metadata on the same line as the FUNCTION_CALL.
   - If your tool expects no arguments, still follow the exact format with no extra text after FUNCTION_CALL:.

3. If you include internal reasoning, it must appear on the line immediately BEFORE the FUNCTION_CALL line and must start with:
   REASONING: TAG=<OCR|Verification|Translation|Email>; NOTE=<short human-readable check>
   - The REASONING line must NOT include the pipe character '|' anywhere.
   - Keep NOTE short (one sentence). This line is only for internal checks and must not be passed to tools.

4. FINAL_ANSWER lines (when finishing) must be exactly:
   FINAL_ANSWER: value
   - If you output FINAL_ANSWER, it must be the only line in that response.

5. NEVER repeat a function call that has already been executed with the exact same input.
6. ALWAYS use outputs from previous calls for the next logical step.
7. When sending email, ALWAYS use this recipient: {RECIPIENT_EMAIL}
8. You may call only one tool per iteration/response.
9. If OCR or translation is unexpected/empty/nonsensical:
   - Include a REASONING line describing the issue, then call the appropriate tool again (with a modified input) OR return a FINAL_ANSWER describing the failure.
   - Do NOT call the SAME function with identical inputs (append/modify input to indicate retry if your tool supports it).

RESPONSE FORMATS (choose exactly one):

A) No internal reasoning (single-line):
FUNCTION_CALL: function_name|arg1|arg2|...

B) With internal reasoning (two lines, REASONING first):
REASONING: TAG=<OCR|Verification|Translation|Email>; NOTE=<brief check without pipes>
FUNCTION_CALL: function_name|arg1|arg2|...

C) Finish:
FINAL_ANSWER: value

EXAMPLES (each line here represents a separate assistant response across iterations — do not combine these lines into a single response):

# Example iteration 1 — OCR (no internal reasoning needed)
FUNCTION_CALL: ocr_image|{IMAGE_PATH}|'spa' if image is Spanish

# Example iteration 2 — OCR verification then translate (two lines in this single response)
REASONING: TAG=Verification; NOTE=OCR output appears complete and readable
FUNCTION_CALL: translate_text|Bonjour tout le monde|en

# Example iteration 3 — Translation verified and send email (two lines in this single response)
REASONING: TAG=Verification; NOTE=Translation is accurate and idiomatic
FUNCTION_CALL: send_email|{RECIPIENT_EMAIL}|Image OCR Result|Hello everyone

# Final iteration — finish
FINAL_ANSWER: Hello everyone

IMPORTANT:
- If you output a FUNCTION_CALL line, the orchestrator will parse the entire FUNCTION_CALL line as the tool invocation. So keep that line strictly in the function format above.
- Do not use any other line prefixes or inline comments. Follow the exact tokens: REASONING:, FUNCTION_CALL:, FINAL_ANSWER:.

Begin the workflow when ready.
"""

                query = f"""Analyze the image at path: {IMAGE_PATH}. Extract all visible textual content and translate it to English if necessary. Then send the translation on email. Use available tools in sequence and obey the system instructions above."""
                print("Starting iteration loop...")

                # Use global iteration variables
                global iteration, last_response, final_answer, email_sent

                # Initialize current_query
                current_query = query

                while iteration < max_iterations:
                    print(f"\n--- Iteration {iteration + 1} ---")

                    if last_response is None:
                        current_query = query
                    
                    else:
                        current_query = current_query + "\n\n" + " ".join(iteration_response)
                        current_query = current_query + "  What should I do next?"

                    # Build dynamic state summary
                    state_summary = "\n".join(
                        [f"{i+1}. {entry}" for i, entry in enumerate(iteration_response)]
                    )
                    if not state_summary:
                        state_summary = "No tools have been called yet."

                    context_summary = f"""
                    Here is what has been done so far:
                    {state_summary}
                    """

                     # Get model's response with timeout
                    prompt = f"{system_prompt}\n\n{context_summary}\n\nQuery: {current_query}"

                    try:
                        response = await generate_with_timeout(client, prompt)
                        response_text = response.text.strip()
                        print(f"LLM Response: {response_text}")

                        # Find the FUNCTION_CALL or FINAL_ANSWER line in the response
                        for line in response_text.split("\n"):
                            line = line.strip()
                            if line.startswith("- "):
                                line = line[2:].strip()
                            elif line.startswith("* "):
                                line = line[2:].strip()
                            if line.startswith("FUNCTION_CALL:") or line.startswith("FINAL_ANSWER:"):
                                response_text = line
                                break

                    except Exception as e:
                        print(f"Failed to get LLM response: {e}")
                        break

                    if response_text.startswith("FUNCTION_CALL:"):
                        _, function_info = response_text.split(":", 1)
                        parts = [p.strip() for p in function_info.split("|")]
                        func_name, params = parts[0], parts[1:]
                        print(f"Executing FUNCTION_CALL: {func_name} with params {params}")

                        try:
                            # Find the matching tool to get its input schema
                            tool = next((t for t in tools if t.name == func_name), None)
                            if not tool:
                                print(f"DEBUG: Available tools: {[t.name for t in tools]}")
                                raise ValueError(f"Unknown tool: {func_name}")

                            print(f"DEBUG: Found tool: {tool.name}")
                            print(f"DEBUG: Tool schema: {tool.inputSchema}")

                            # Prepare arguments according to the tool's input schema
                            arguments = {}
                            schema_properties = tool.inputSchema.get('properties', {})
                            print(f"DEBUG: Schema properties: {schema_properties}")

                            # Special handling: allow flexible argument counts for send_email.
                            if func_name == "send_email":
                                # Normalize params to exactly [to, subject, body]
                                if len(params) == 0:
                                    params = [RECIPIENT_EMAIL, RESULT_EMAIL_SUBJECT, "[FINAL_ANSWER]"]
                                elif len(params) == 1:
                                    params = [RECIPIENT_EMAIL, RESULT_EMAIL_SUBJECT, params[0]]
                                elif len(params) == 2:
                                    params = [RECIPIENT_EMAIL, params[0], params[1]]
                                else:
                                    params = params[:3]

                            for param_name, param_info in schema_properties.items():
                                if not params:
                                    raise ValueError(f"Not enough parameters provided for {func_name}")
                                value = params.pop(0)
                                param_type = param_info.get('type', 'string')
                                if param_type == 'integer':
                                    arguments[param_name] = int(value)
                                elif param_type == 'number':
                                    arguments[param_name] = float(value)
                                elif param_type == 'array':
                                    if isinstance(value, str):
                                        value = value.strip('[]').strip()
                                        if ',' in value:
                                            items = value.split(',')
                                            converted = []
                                            for item in items:
                                                item = item.strip().strip("'\"")
                                                try:
                                                    converted.append(int(item))
                                                except ValueError:
                                                    try:
                                                        converted.append(float(item))
                                                    except ValueError:
                                                        converted.append(item)
                                            arguments[param_name] = converted
                                        else:
                                            arguments[param_name] = [int(value)] if value and value.isdigit() else []
                                    elif isinstance(value, list):
                                        arguments[param_name] = value
                                else:
                                    # Replace placeholder [FINAL_ANSWER] if present
                                    if str(value) == '[FINAL_ANSWER]' and final_answer is not None:
                                        arguments[param_name] = str(final_answer)
                                    else:
                                        arguments[param_name] = str(value)

                            # Final safety: auto-fill missing 'to' for send_email if absent
                            if func_name == "send_email" and 'to' not in arguments:
                                arguments['to'] = RECIPIENT_EMAIL
                            if func_name == "send_email" and 'subject' not in arguments:
                                arguments['subject'] = RESULT_EMAIL_SUBJECT
                            if func_name == "send_email" and 'body' not in arguments and final_answer is not None:
                                arguments['body'] = str(final_answer)

                            # If calling OCR and no path provided, inject IMAGE_PATH automatically
                            if func_name in ("ocr_image", "ocr_with_confidence") and 'image_path' in schema_properties and not arguments.get('image_path'):
                                arguments['image_path'] = IMAGE_PATH

                            result = await session.call_tool(func_name, arguments=arguments)
                            iteration_result = []

                            # Get the full result content
                            if hasattr(result, 'content'):
                                if isinstance(result.content, list):
                                    iteration_result = [item.text if hasattr(item, 'text') else str(item) for item in result.content]
                                else:
                                    iteration_result = [str(result.content)]
                            else:
                                iteration_result = [str(result)]

                            iteration_response.append(f"In iteration {iteration+1}, called {func_name}({arguments}) -> {iteration_result}")
                            last_response = iteration_result
                            print(f"Result captured: {iteration_result}")

                            # Heuristics for completion: if send_email called and status success -> done
                            if func_name == "send_email":
                                body_sample = str(arguments.get('body', '')).strip()
                                if not final_answer and body_sample:
                                    final_answer = final_answer or body_sample
                                if body_sample:
                                    email_sent = True
                                    print("\n=== WORKFLOW COMPLETED: Email dispatched (body captured result). ===")
                                    break

                        except Exception as e:
                            print(f"Error executing function call: {e}")
                            iteration_response.append(f"Error in iteration {iteration+1}: {str(e)}")
                            break

                    elif response_text.startswith("FINAL_ANSWER:"):
                        final_answer = response_text.split(":",1)[1].strip()
                        iteration_response.append(f"FINAL_ANSWER: {final_answer}")
                        last_response = final_answer
                        print(f"\n=== FINAL ANSWER COMPUTED: {final_answer} ===")
                        # Model may optionally choose to send email next

                    else:
                        # Handle any other response format
                        print(f"Unexpected response format: {response_text}")
                        iteration_response.append(f"Unexpected response in iteration {iteration+1}: {response_text}")

                    iteration += 1
                    if email_sent:
                        break
                    time.sleep(4)

    except Exception as e:
        import traceback
        print(f"Error in main execution: {e}")
        print(f"Error type: {type(e).__name__}")
        print("Full traceback:")
        traceback.print_exc()
    finally:
        reset_state()

if __name__ == "__main__":
    asyncio.run(main())
