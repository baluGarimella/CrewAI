"""
RM Call Intelligence — CrewAI + GPT-4 + Whisper
Analyses bank Relationship Manager ↔ Customer call recordings.
Extracts: Main Discussion Points & Client Questions.
"""

import os
import sys
from pathlib import Path
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
import openai


# ─────────────────────────────────────────────
#  Step 1: Transcribe audio via Whisper
# ─────────────────────────────────────────────

def transcribe_audio(audio_path: str, client: openai.OpenAI) -> str:
    print(f"\n🎙️  Transcribing call recording: {Path(audio_path).name}")
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
            prompt=(
                "This is a phone call between a bank Relationship Manager and a customer. "
                "The RM is a bank employee. The customer may ask about loans, investments, "
                "accounts, credit cards, or other banking products."
            )
        )
    print("✅  Transcription complete.\n")
    return transcript


# ─────────────────────────────────────────────
#  Step 2: CrewAI multi-agent pipeline
# ─────────────────────────────────────────────

def run_rm_call_crew(transcript: str, openai_api_key: str) -> dict:
    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0.2,
        openai_api_key=openai_api_key,
    )

    # ── Agent 1: Call Structuring Specialist ──────────────────────────────
    call_structurer = Agent(
        role="Banking Call Structuring Specialist",
        goal=(
            "Parse and structure a raw phone call transcript between a bank "
            "Relationship Manager (RM) and a client into clean, labelled dialogue."
        ),
        backstory=(
            "You are a senior compliance analyst at a private bank with 15 years of "
            "experience reviewing client-advisor call recordings. You are expert at "
            "identifying which speaker is the RM and which is the client, cleaning "
            "transcription noise, and producing a structured, readable call record."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # ── Agent 2: Discussion Points Analyst ───────────────────────────────
    discussion_analyst = Agent(
        role="RM Call Discussion Points Analyst",
        goal=(
            "Identify and summarise all main topics discussed during the RM-client call, "
            "covering products, services, account matters, and any advice given."
        ),
        backstory=(
            "You are a banking product specialist and call quality analyst. "
            "You have deep knowledge of retail and private banking products — "
            "savings, loans, investments, credit, insurance, and advisory services. "
            "You extract the substance of what was discussed and present it clearly "
            "for management review and CRM logging."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # ── Agent 3: Client Questions Extractor ──────────────────────────────
    client_questions_extractor = Agent(
        role="Client Enquiry & Questions Extractor",
        goal=(
            "Extract every question, concern, or request raised by the client during "
            "the call, noting whether each was answered, pending, or unresolved."
        ),
        backstory=(
            "You are a client experience analyst at a bank. Your job is to ensure "
            "no client question or concern is ever missed. You review call transcripts "
            "and meticulously log every query the client raised — explicit questions, "
            "implied concerns, and unresolved requests — so the RM can follow up "
            "and the bank can track client needs."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────

    structure_task = Task(
        description=(
            "You have received the following raw transcript from an RM-client phone call:\n\n"
            "---\n"
            f"{transcript}\n"
            "---\n\n"
            "Do the following:\n"
            "1. Identify which speaker is the Relationship Manager (label as 'RM') "
            "and which is the Client (label as 'Client'). Use context clues — "
            "the RM will introduce the bank, offer products, give advice; "
            "the Client will ask questions and respond to offers.\n"
            "2. Fix obvious transcription errors and clean the text.\n"
            "3. Format the transcript as a clean dialogue with clear RM/Client labels.\n"
            "4. Note the approximate call duration if inferable.\n\n"
            "Return only the cleaned, structured transcript."
        ),
        expected_output=(
            "A clean, speaker-labelled transcript of the RM-client call. "
            "Each line begins with 'RM:' or 'Client:'. Transcription errors corrected."
        ),
        agent=call_structurer,
    )

    discussion_task = Task(
        description=(
            "Using the structured call transcript from the previous task, extract "
            "the main discussion points of the call.\n\n"
            "Group them into clear topics, for example:\n"
            "- Account / product topics discussed\n"
            "- Advice or recommendations made by the RM\n"
            "- Offers, promotions, or products pitched\n"
            "- Client's financial situation or needs mentioned\n"
            "- Decisions or agreements reached\n\n"
            "Present as a numbered list of concise bullet points. "
            "Start with a 2-3 sentence call overview."
        ),
        expected_output=(
            "A brief call overview followed by a numbered list of main discussion "
            "points, grouped by topic where relevant."
        ),
        agent=discussion_analyst,
        context=[structure_task],
    )

    questions_task = Task(
        description=(
            "Using the structured call transcript, extract ALL questions and concerns "
            "raised by the Client.\n\n"
            "For each item:\n"
            "- Quote or closely paraphrase the client's question/concern\n"
            "- State whether it was: ✅ Answered by RM | ⏳ Partially answered | ❌ Unanswered\n"
            "- If answered, give a one-line summary of the RM's response\n\n"
            "Also flag any urgent or sensitive client concerns (e.g. complaints, "
            "financial distress, regulatory queries) with a ⚠️ symbol.\n\n"
            "Present as a numbered list."
        ),
        expected_output=(
            "A numbered list of all client questions and concerns, each with "
            "answered/unanswered status and a brief note on the RM's response."
        ),
        agent=client_questions_extractor,
        context=[structure_task],
    )

    # ── Crew ──────────────────────────────────────────────────────────────

    crew = Crew(
        agents=[call_structurer, discussion_analyst, client_questions_extractor],
        tasks=[structure_task, discussion_task, questions_task],
        process=Process.sequential,
        verbose=True,
    )

    crew.kickoff()

    return {
        "structured_transcript": structure_task.output.raw if structure_task.output else "",
        "discussion_points":     discussion_task.output.raw if discussion_task.output else "",
        "client_questions":      questions_task.output.raw if questions_task.output else "",
    }


# ─────────────────────────────────────────────
#  Step 3: Format & save report
# ─────────────────────────────────────────────

SEPARATOR = "═" * 65

def print_and_save_report(results: dict, audio_path: str):
    audio_name = Path(audio_path).name
    output_file = Path(audio_path).stem + "_call_analysis.txt"

    lines = [
        SEPARATOR,
        "  RM CALL INTELLIGENCE REPORT",
        f"  Recording : {audio_name}",
        SEPARATOR,
        "",
        "▌ MAIN DISCUSSION POINTS",
        "─" * 65,
        results["discussion_points"],
        "",
        "▌ CLIENT QUESTIONS & CONCERNS",
        "─" * 65,
        results["client_questions"],
        "",
        "▌ STRUCTURED TRANSCRIPT",
        "─" * 65,
        results["structured_transcript"],
        "",
        SEPARATOR,
    ]

    report = "\n".join(lines)

    # Print to terminal
    print("\n\n" + report)

    # Save to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n✅  Report saved → {output_file}\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def main():
    print("\n" + SEPARATOR)
    print("  🏦  RM Call Intelligence  |  CrewAI + GPT-4 + Whisper")
    print(SEPARATOR)

    # Validate env
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("\n❌  OPENAI_API_KEY not set.")
        print("    Run:  export OPENAI_API_KEY=sk-...")
        sys.exit(1)

    # Validate args
    if len(sys.argv) < 2:
        print("\nUsage:  python main.py <path-to-call-recording>")
        print("        python main.py /recordings/call_20240512.mp3")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not Path(audio_path).exists():
        print(f"\n❌  File not found: {audio_path}")
        sys.exit(1)

    supported = {".mp3", ".mp4", ".wav", ".m4a", ".mpeg", ".mpga", ".webm"}
    if Path(audio_path).suffix.lower() not in supported:
        print(f"\n⚠️   Unsupported format: {Path(audio_path).suffix}")
        print(f"    Supported: {', '.join(sorted(supported))}")
        sys.exit(1)

    oai_client = openai.OpenAI(api_key=openai_api_key)

    # 1. Transcribe
    transcript = transcribe_audio(audio_path, oai_client)

    # 2. Analyse
    print("🤖  Launching CrewAI RM Call Analysis Pipeline...\n")
    results = run_rm_call_crew(transcript, openai_api_key)

    # 3. Report
    print_and_save_report(results, audio_path)


if __name__ == "__main__":
    main()
