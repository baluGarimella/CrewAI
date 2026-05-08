# 🏦 RM Call Intelligence — CrewAI + GPT-4 + Whisper

Analyses **bank Relationship Manager ↔ Customer call recordings**.  
Automatically transcribes the audio and runs a 3-agent CrewAI pipeline to extract:

- 📋 **Main Discussion Points** — what was talked about, products mentioned, advice given
- ❓ **Client Questions & Concerns** — every query the client raised, with answered/unanswered status

---

## Architecture

```
Call Recording (MP3/WAV/M4A/...)
          │
          ▼
  ┌───────────────────┐
  │  OpenAI Whisper   │  ← Transcription (banking-context prompt)
  └───────────────────┘
          │  raw transcript
          ▼
┌─────────────────────────────────────────────────┐
│               CrewAI Pipeline                   │
│                                                 │
│  Agent 1: Call Structuring Specialist           │
│    • Labels speakers as RM / Client             │
│    • Fixes transcription errors                 │
│    • Produces clean dialogue                    │
│                                                 │
│  Agent 2: Discussion Points Analyst             │
│    • Products & services discussed              │
│    • RM advice / recommendations                │
│    • Decisions & agreements reached             │
│                                                 │
│  Agent 3: Client Enquiry Extractor              │
│    • Every question the client asked            │
│    • Answered ✅ / Partial ⏳ / Unanswered ❌   │
│    • Flags urgent / sensitive concerns ⚠️       │
└─────────────────────────────────────────────────┘
          │
          ▼
  Terminal output  +  <recording>_call_analysis.txt
```

---

## Agents

| # | Agent | Responsibility |
|---|-------|---------------|
| 1 | **Call Structuring Specialist** | Labels RM vs Client, cleans transcript |
| 2 | **Discussion Points Analyst** | Extracts topics, products, advice, decisions |
| 3 | **Client Enquiry Extractor** | Logs all client questions with resolution status |

---

## Setup

### 1. Create a virtual environment

```bash
cd rm_call_crew
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key

```bash
export OPENAI_API_KEY=sk-your-key-here       # macOS / Linux
set OPENAI_API_KEY=sk-your-key-here          # Windows CMD
$env:OPENAI_API_KEY="sk-your-key-here"       # Windows PowerShell
```

---

## Usage

```bash
python main.py /path/to/call/recording.mp3
```

### Examples

```bash
# Analyse a single call
python main.py /recordings/rm_call_20240512_john_doe.mp3

# Works with all common audio formats
python main.py call.wav
python main.py call.m4a
python main.py call.mp4
```

### Supported audio formats

`mp3` · `mp4` · `wav` · `m4a` · `mpeg` · `mpga` · `webm`

---

## Output

Results are printed to the terminal and saved as:

```
<recording-filename>_call_analysis.txt
```

### Sample output structure

```
═══════════════════════════════════════════════════════════════════
  RM CALL INTELLIGENCE REPORT
  Recording : rm_call_20240512.mp3
═══════════════════════════════════════════════════════════════════

▌ MAIN DISCUSSION POINTS
─────────────────────────────────────────────────────────────────
Overview: 12-minute call between RM Sarah and client Mr. Raj Kumar
discussing his existing fixed deposit maturity and reinvestment options.

1. Fixed Deposit Maturity
   • Client's ₹5L FD matures on 20 May 2024
   • RM presented two reinvestment options: FD renewal at 7.1% or
     Debt Mutual Fund with potential 8-9% returns

2. Investment Risk Appetite
   • Client confirmed low-to-moderate risk tolerance
   • RM recommended a 70/30 split: FD + Debt MF

3. KYC Update Required
   • Client's address proof is expired
   • RM to send KYC update link via registered email

▌ CLIENT QUESTIONS & CONCERNS
─────────────────────────────────────────────────────────────────
1. "What is the current FD interest rate?"
   Status: ✅ Answered
   RM Response: 7.1% p.a. for 1-year tenure

2. "Is the mutual fund principal safe?"
   Status: ✅ Answered
   RM Response: Explained debt MF risks; not capital guaranteed

3. "Can I split the amount between FD and MF?"
   Status: ✅ Answered
   RM Response: Yes, minimum ₹1000 per instrument

4. "Will I get a callback before maturity?" ⚠️
   Status: ❌ Unanswered
   RM Response: Not addressed — follow-up required
```

---

## Configuration

To adjust the LLM model or temperature, edit `main.py`:

```python
llm = ChatOpenAI(
    model="gpt-4",        # swap to "gpt-4o" for lower cost
    temperature=0.2,      # 0.0 = deterministic, 1.0 = creative
    openai_api_key=openai_api_key,
)
```

---

## Cost Estimate

| Step | Model | ~Cost per 10-min call |
|------|-------|----------------------|
| Transcription | Whisper | ~$0.06 |
| Analysis (3 agents) | GPT-4 | ~$0.30–$0.80 |
| **Total** | | **~$0.40–$0.90** |

> Use `gpt-4o` instead of `gpt-4` to cut LLM costs by ~50%.
