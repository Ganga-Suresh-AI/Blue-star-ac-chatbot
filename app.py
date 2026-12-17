from flask import Flask, request, jsonify
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import re

app = Flask(__name__)

# Read and normalize the PDF
pdf = PdfReader("2-ton-blue-star-d-series-split-ac.pdf")

text = ""
for page in pdf.pages:
    text += (page.extract_text() or "") + "\n"

text = re.sub(r"[ \t]+", " ", text)
chunks = [
    chunk.strip()
    for chunk in re.split(r"\n\s*\n", text)
    if chunk.strip()
]

# Fixed chunks are a fallback for PDFs with unusually weak paragraph formatting.
if len(chunks) < 3:
    chunks = [
        text[i:i+700]
        for i in range(0, len(text), 500)
        if text[i:i+700].strip()
    ]

# Use word pairs and sublinear weighting to improve matching of short manual text.
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)
vectors = vectorizer.fit_transform(chunks)

QUERY_EXPANSIONS = {
    "operate": "switch on off remote control press button operation",
    "turn on": "switch on off remote control press button operation",
    "power": "switch on off remote control press button",
    "safety": "safety precaution battery corrosion remote handset",
    "troubleshoot": "troubleshoot problem error beep test mode",
    "problem": "troubleshoot problem error beep test mode",
}


# Chatbot webpage
@app.route("/")
def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Blue Star AC Assistant</title>
        <style>
            :root {
                --navy: #082a4d;
                --blue: #0878b9;
                --sky: #bde9ff;
                --ice: #eef8fd;
                --white: #ffffff;
                --ink: #18344e;
                --muted: #75889a;
                --line: #dbeaf3;
            }

            * { box-sizing: border-box; }

            body {
                margin: 0;
                min-height: 100vh;
                font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                color: var(--ink);
                background:
                    radial-gradient(circle at 12% 15%, rgba(255,255,255,.95) 0 3px, transparent 4px),
                    radial-gradient(circle at 88% 82%, rgba(255,255,255,.8) 0 2px, transparent 3px),
                    linear-gradient(145deg, #dff4ff 0%, #f7fbfd 58%, #d6eef9 100%);
                background-size: 38px 38px, 28px 28px, auto;
                display: grid;
                place-items: center;
                padding: 24px;
            }

            .shell {
                width: min(1120px, 100%);
                height: min(780px, calc(100vh - 48px));
                min-height: 560px;
                display: grid;
                grid-template-columns: 280px 1fr;
                overflow: hidden;
                border: 1px solid rgba(255,255,255,.9);
                border-radius: 28px;
                background: rgba(255,255,255,.82);
                box-shadow: 0 24px 70px rgba(31,105,143,.18);
                backdrop-filter: blur(18px);
            }

            .sidebar {
                position: relative;
                display: flex;
                flex-direction: column;
                padding: 32px 26px 24px;
                color: white;
                background:
                    linear-gradient(155deg, rgba(8,42,77,.96), rgba(13,116,168,.92)),
                    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='280' height='280'%3E%3Ccircle cx='238' cy='40' r='65' fill='none' stroke='%23ffffff' stroke-opacity='.06'/%3E%3Ccircle cx='238' cy='40' r='100' fill='none' stroke='%23ffffff' stroke-opacity='.04'/%3E%3C/svg%3E");
                overflow: hidden;
            }

            .brand { display: flex; align-items: center; gap: 12px; }
            .brand-mark {
                width: 48px;
                height: 48px;
                display: grid;
                place-items: center;
                border-radius: 15px;
                background: rgba(255,255,255,.14);
                border: 1px solid rgba(255,255,255,.18);
                font-size: 25px;
                box-shadow: inset 0 1px 0 rgba(255,255,255,.18);
            }
            .brand-name { font-weight: 800; letter-spacing: -.3px; font-size: 18px; }
            .brand-sub { margin-top: 3px; color: #cde9f8; font-size: 12px; }

            .status-card {
                margin-top: 38px;
                padding: 18px;
                border-radius: 18px;
                background: rgba(255,255,255,.1);
                border: 1px solid rgba(255,255,255,.12);
            }
            .status-card .label { color: #b9dbea; font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; }
            .status-row { display: flex; align-items: center; gap: 9px; margin-top: 10px; font-weight: 700; }
            .pulse { width: 9px; height: 9px; border-radius: 50%; background: #75d9a4; box-shadow: 0 0 0 5px rgba(117,217,164,.13); }

            .suggestions { margin-top: 28px; }
            .suggestions h3 { margin: 0 0 12px; font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; color: #b9dbea; }
            .prompt {
                width: 100%;
                margin-bottom: 8px;
                padding: 11px 12px;
                border: 1px solid rgba(255,255,255,.11);
                border-radius: 12px;
                background: rgba(255,255,255,.07);
                color: white;
                text-align: left;
                font: inherit;
                font-size: 13px;
                cursor: pointer;
                transition: .18s ease;
            }
            .prompt:hover { background: rgba(255,255,255,.16); transform: translateX(3px); }

            .sidebar-footer { margin-top: auto; color: #afd1e3; font-size: 11px; }

            .chat-panel { min-width: 0; display: grid; grid-template-rows: 82px minmax(0, 1fr) auto; background: rgba(255,255,255,.94); }
            .chat-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0 30px;
                border-bottom: 1px solid var(--line);
            }
            .chat-title h1 { margin: 0; font-size: 18px; letter-spacing: -.3px; }
            .chat-title p { margin: 4px 0 0; color: var(--muted); font-size: 12px; }
            .manual-badge { padding: 8px 11px; border-radius: 99px; background: var(--ice); color: var(--blue); font-size: 12px; font-weight: 700; }

            #messages {
                min-height: 0;
                overflow-y: auto;
                padding: 28px 30px 18px;
                scroll-behavior: smooth;
            }
            #messages::-webkit-scrollbar { width: 8px; }
            #messages::-webkit-scrollbar-thumb { background: #cfdee7; border-radius: 99px; }

            .message-row { display: flex; gap: 10px; margin-bottom: 18px; animation: arrive .28s ease-out; }
            .message-row.user { justify-content: flex-end; }
            .avatar {
                flex: 0 0 auto;
                width: 34px;
                height: 34px;
                display: grid;
                place-items: center;
                border-radius: 11px;
                background: linear-gradient(135deg, #0878b9, #5bb9df);
                color: white;
                font-size: 16px;
            }
            .bubble {
                max-width: 74%;
                padding: 13px 15px;
                border-radius: 5px 17px 17px 17px;
                background: #eff6fa;
                border: 1px solid #e4eef4;
                line-height: 1.55;
                font-size: 14px;
                white-space: pre-wrap;
                word-break: break-word;
            }
            .message-row.user .bubble {
                border-radius: 17px 5px 17px 17px;
                border: none;
                background: var(--blue);
                color: white;
            }

            .welcome {
                height: 100%;
                min-height: 320px;
                display: grid;
                place-content: center;
                text-align: center;
                color: var(--muted);
            }
            .welcome-icon {
                width: 74px;
                height: 74px;
                margin: 0 auto 18px;
                display: grid;
                place-items: center;
                border-radius: 24px;
                background: linear-gradient(145deg, #eff9ff, #d5effa);
                color: #0878b9;
                font-size: 36px;
                box-shadow: 0 12px 30px rgba(37,142,188,.13);
            }
            .welcome h2 { margin: 0 0 8px; color: var(--ink); font-size: 21px; }
            .welcome p { max-width: 390px; margin: 0; font-size: 13px; line-height: 1.6; }

            .typing { display: flex; gap: 5px; align-items: center; height: 18px; }
            .typing i { width: 6px; height: 6px; border-radius: 50%; background: #8aa2b2; animation: bounce 1s infinite; }
            .typing i:nth-child(2) { animation-delay: .14s; }
            .typing i:nth-child(3) { animation-delay: .28s; }

            .composer-wrap { padding: 14px 30px 22px; }
            .composer {
                display: flex;
                align-items: center;
                gap: 10px;
                padding: 7px 7px 7px 16px;
                border: 1px solid var(--line);
                border-radius: 17px;
                background: white;
                box-shadow: 0 8px 28px rgba(44,112,145,.08);
                transition: border-color .18s, box-shadow .18s;
            }
            .composer:focus-within { border-color: #91c9e3; box-shadow: 0 8px 28px rgba(44,112,145,.12), 0 0 0 3px rgba(8,120,185,.07); }
            #question { flex: 1; min-width: 0; border: none; outline: none; color: var(--ink); background: transparent; font: inherit; font-size: 14px; }
            #question::placeholder { color: #9aaaba; }
            #send {
                width: 44px;
                height: 44px;
                flex: 0 0 auto;
                border: none;
                border-radius: 13px;
                background: var(--blue);
                color: white;
                cursor: pointer;
                font-size: 18px;
                transition: .18s;
            }
            #send:hover { background: #066ca6; transform: translateY(-1px); }
            #send:disabled { opacity: .55; cursor: wait; transform: none; }

            @keyframes arrive { from { opacity: 0; transform: translateY(7px); } to { opacity: 1; transform: none; } }
            @keyframes bounce { 0%,60%,100% { transform: translateY(0); } 30% { transform: translateY(-4px); } }

            @media (max-width: 760px) {
                body { padding: 0; }
                .shell { height: 100vh; min-height: 480px; grid-template-columns: 1fr; border: none; border-radius: 0; }
                .sidebar { display: none; }
                .chat-panel { grid-template-rows: 70px minmax(0,1fr) auto; }
                .chat-header { padding: 0 18px; }
                .manual-badge { display: none; }
                #messages { padding: 20px 16px 12px; }
                .bubble { max-width: 86%; }
                .composer-wrap { padding: 10px 12px 12px; }
                .welcome { min-height: 260px; }
            }
        </style>
    </head>
    <body>
        <main class="shell">
            <aside class="sidebar">
                <div class="brand">
                    <div class="brand-mark">❄</div>
                    <div>
                        <div class="brand-name">Blue Star</div>
                        <div class="brand-sub">AC Intelligence</div>
                    </div>
                </div>

                <div class="status-card">
                    <div class="label">Assistant status</div>
                    <div class="status-row"><span class="pulse"></span> Manual assistant online</div>
                </div>

                <div class="suggestions">
                    <h3>Quick questions</h3>
                    <button class="prompt" data-question="How do I operate the air conditioner?">How do I operate it?</button>
                    <button class="prompt" data-question="How do I clean the filters?">How do I clean the filters?</button>
                    <button class="prompt" data-question="What safety precautions should I follow?">Safety precautions</button>
                    <button class="prompt" data-question="How do I troubleshoot common problems?">Troubleshooting help</button>
                </div>

                <div class="sidebar-footer">Answers grounded in your product manual</div>
            </aside>

            <section class="chat-panel">
                <header class="chat-header">
                    <div class="chat-title">
                        <h1>AC Support Assistant</h1>
                        <p>Ask a question from the manual</p>
                    </div>
                    <div class="manual-badge">PDF connected</div>
                </header>

                <div id="messages">
                    <div class="welcome" id="welcome">
                        <div>
                            <div class="welcome-icon">❄</div>
                            <h2>How can I help you today?</h2>
                            <p>Ask about features, operation, maintenance, safety, or troubleshooting for your Blue Star AC.</p>
                        </div>
                    </div>
                </div>

                <div class="composer-wrap">
                    <form class="composer" id="chatForm">
                        <input id="question" autocomplete="off" placeholder="Ask about your AC..." aria-label="Your question">
                        <button id="send" type="submit" aria-label="Send message">➤</button>
                    </form>
                </div>
            </section>
        </main>

        <script>
            const messages = document.getElementById("messages");
            const form = document.getElementById("chatForm");
            const input = document.getElementById("question");
            const sendButton = document.getElementById("send");

            function addMessage(text, role) {
                const welcome = document.getElementById("welcome");
                if (welcome) welcome.remove();

                const row = document.createElement("div");
                row.className = "message-row " + role;

                if (role === "bot") {
                    const avatar = document.createElement("div");
                    avatar.className = "avatar";
                    avatar.textContent = "❄";
                    row.appendChild(avatar);
                }

                const bubble = document.createElement("div");
                bubble.className = "bubble";
                bubble.textContent = text;
                row.appendChild(bubble);
                messages.appendChild(row);
                messages.scrollTop = messages.scrollHeight;
                return bubble;
            }

            async function sendQuestion(question) {
                question = question.trim();
                if (!question) return;

                addMessage(question, "user");
                input.value = "";
                sendButton.disabled = true;

                const typing = addMessage("", "bot");
                typing.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';

                try {
                    const response = await fetch("/ask", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({question})
                    });
                    if (!response.ok) throw new Error("The assistant could not respond.");
                    const data = await response.json();
                    typing.textContent = data.answer;
                } catch (error) {
                    typing.textContent = "Sorry, I couldn't connect to the assistant right now.";
                } finally {
                    sendButton.disabled = false;
                    input.focus();
                    messages.scrollTop = messages.scrollHeight;
                }
            }

            form.addEventListener("submit", event => {
                event.preventEventDefault?.();
                event.preventDefault();
                sendQuestion(input.value);
            });

            document.querySelectorAll(".prompt").forEach(button => {
                button.addEventListener("click", () => sendQuestion(button.dataset.question));
            });
        </script>
    </body>
    </html>
    """


# Answer questions

@app.route("/ask", methods=["POST"])
def ask():
    question = (request.json or {}).get("question", "").strip()

    if not question:
        return jsonify({"answer": "Please enter a question about your Blue Star AC."})

    expanded_query = question
    lowered_question = question.lower()
    for keyword, expansion in QUERY_EXPANSIONS.items():
        if keyword in lowered_question:
            expanded_query += " " + expansion

    query_vector = vectorizer.transform([expanded_query])
    scores = cosine_similarity(query_vector, vectors)[0]

    best_indices = scores.argsort()[-5:][::-1]

    context = "\n\n".join(
        chunks[i] for i in best_indices
    )

    print("QUESTION:", question)
    print("BEST MATCH SCORE:", scores[best_indices[0]])
    print("RETRIEVED PDF CONTENT:", context)

    if scores[best_indices[0]] < 0.035:
        return jsonify({
            "answer": "I don't have enough information in this product manual to answer that reliably. Please ask about operating the remote, ECO mode, Fix & Lock, Self Clean, or battery care."
        })

    prompt = f"""
    You are a helpful Blue Star AC chatbot.
    Answer using ONLY the manual information below.
    If the requested detail is missing, clearly say that the manual does not provide that detail.
    Do not invent troubleshooting steps or instructions.

    MANUAL:
    {context}

    QUESTION:
    {question}
    """

    try:
        result = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "llama3.2",
                "messages": [{"role": "user", "content": prompt}],
                "stream": False
            },
            timeout=180
        )

        result.raise_for_status()
        answer = result.json()["message"]["content"]

    except Exception as e:
        answer = "Error connecting to Ollama: " + str(e)

    return jsonify({"answer": answer})



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
