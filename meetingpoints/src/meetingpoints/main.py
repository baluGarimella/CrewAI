#!/usr/bin/env python
import sys
import warnings

from datetime import datetime

from meetingpoints.crew import Meetingpoints

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information

def run():
    """
    Run the crew.
    """
      # In a real scenario, this would be the path to your .mp3 or a pre-loaded transcript
    # For this example, we pass the 'call_audio_path' as an input variable
    inputs = {
        'call_audio_path': 'C:\\Users\\Home\\Downloads\\sample-speech-1m.mp3',
        'current_date': '2023-10-27',
        'rm_name': 'Alex Thompson'
    }

    try:
        Meetingpoints().crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")
