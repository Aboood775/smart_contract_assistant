import os
import gradio as gr
import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE = "http://localhost:8000"
DEFAULT_API_KEY = os.getenv("XAI_API_KEY", "")


def _post(endpoint: str, **kwargs) -> dict:
    try:
        resp = requests.post(f"{API_BASE}{endpoint}", **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to backend. Make sure FastAPI is running on port 8000."}
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return {"error": f"{detail}"}


def upload_document(file, api_key):
    if file is None:
        return "Please select a file."
    if not api_key.strip():
        return "Please enter your xAI API key."

    with open(file.name, "rb") as f:
        result = _post(
            "/ingest",
            files={"file": (file.name.split("/")[-1], f)},
            data={"api_key": api_key.strip()},
        )

    if "error" in result:
        return result["error"]

    return f"{result['message']}\nChunks created: {result['num_chunks']}"


def ask_question(question, history, api_key):
    if not question.strip():
        return history, ""

    if not api_key.strip():
        history.append((question, "Please enter your xAI API key in the Upload tab."))
        return history, ""

    result = _post(
        "/ask",
        json={"question": question, "api_key": api_key.strip()},
    )

    answer = result.get("error") or result.get("answer", "No answer returned.")
    history.append((question, answer))
    return history, ""


def reset_chat():
    _post("/reset")
    return [], "Conversation history cleared."


def get_summary(api_key):
    if not api_key.strip():
        return "Please enter your xAI API key."

    result = _post(
        "/summarize",
        json={"api_key": api_key.strip()},
    )

    return result.get("error") or result.get("summary", "No summary returned.")


with gr.Blocks(
    title="Smart Contract Assistant",
    theme=gr.themes.Soft(primary_hue="blue"),
) as demo:

    gr.Markdown(
        "# Smart Contract Assistant\n"
        "Upload a contract and ask questions. Powered by Grok + FAISS."
    )

    with gr.Tab("Upload Document"):
        api_key_input = gr.Textbox(
            label="xAI API Key",
            placeholder="xai-...",
            type="password",
            value=DEFAULT_API_KEY,
        )

        file_input = gr.File(
            label="Upload PDF or DOCX",
            file_types=[".pdf", ".docx"],
        )

        upload_btn = gr.Button(
            "Ingest Document",
            variant="primary",
        )

        upload_status = gr.Textbox(
            label="Status",
            interactive=False,
            lines=3,
        )

        upload_btn.click(
            fn=upload_document,
            inputs=[file_input, api_key_input],
            outputs=upload_status,
        )

    with gr.Tab("Chat"):
        chatbot = gr.Chatbot(
    label="Conversation",
    height=450,
    # امسح سطر bubble_full_width من هنا
)

        with gr.Row():
            question_input = gr.Textbox(
                label="Your question",
                placeholder="e.g. What are the payment terms?",
                scale=5,
            )

            send_btn = gr.Button(
                "Send",
                variant="primary",
                scale=1,
            )

        reset_btn = gr.Button(
            "Clear Conversation",
            variant="secondary",
        )

        reset_status = gr.Textbox(
            label="",
            interactive=False,
            lines=1,
            visible=False,
        )

        send_btn.click(
            fn=ask_question,
            inputs=[question_input, chatbot, api_key_input],
            outputs=[chatbot, question_input],
        )

        question_input.submit(
            fn=ask_question,
            inputs=[question_input, chatbot, api_key_input],
            outputs=[chatbot, question_input],
        )

        reset_btn.click(
            fn=reset_chat,
            inputs=[],
            outputs=[chatbot, reset_status],
        )

    with gr.Tab("Summary"):
        summarize_btn = gr.Button(
            "Generate Summary",
            variant="primary",
        )

        summary_output = gr.Markdown()

        summarize_btn.click(
            fn=get_summary,
            inputs=[api_key_input],
            outputs=summary_output,
        )

    gr.Markdown(
        "Disclaimer: For informational purposes only. "
        "Not legal advice. All data stays local."
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )