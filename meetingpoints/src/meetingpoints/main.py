#!/usr/bin/env python
import sys
import warnings

from datetime import datetime

from meetingpoints.crew import Meetingpoints

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")


def run():
    """
    Run the crew.
    """
    inputs = {
        'call_audio_path': 'C:\\Users\\Home\\Downloads\\sample-speech-2.mp3',
        'current_date': '2023-10-27',
        'rm_name': 'Alex Thompson'
    }

    try:
        Meetingpoints().crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")
