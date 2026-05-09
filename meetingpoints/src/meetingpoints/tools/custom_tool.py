from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field
from openai import OpenAI


class TranscribeMeetingInput(BaseModel):
    """Input schema for TranscribeMeetingTool."""
    audio_path: str = Field(..., description="Path to the audio file to transcribe.")

class TranscribeMeetingTool(BaseTool):
    name: str = "Transcribe Meeting"
    description: str = "Transcribes an audio file into text for the agent to analyze."
    args_schema: Type[BaseModel] = TranscribeMeetingInput

    def _run(self, audio_path: str) -> str:
        print(f"TranscribeMeetingTool: Received audio path: {audio_path}")
        client = OpenAI()
        with open(audio_path, "rb") as audio:
            return client.audio.transcriptions.create(
                model="whisper-1", 
                file=audio, 
                response_format="text"
            )
