from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from .tools.custom_tool import TranscribeMeetingTool

@CrewBase
class Meetingpoints():
    """Meetingpoints crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def transcription_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config['transcription_specialist'], # type: ignore[index]
            verbose=True,
            tools=[TranscribeMeetingTool()]
        )

    @agent
    def conversion_points_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config['conversion_points_specialist'], # type: ignore[index]
            verbose=True
        )

    @task
    def transcription_task(self) -> Task:
        return Task(
            config=self.tasks_config['transcription_task'], # type: ignore[index]
            output_file='meeting_analysis2.md'
        )

    @task
    def conversion_points_task(self) -> Task:
        return Task(
            config=self.tasks_config['conversion_points_task'], # type: ignore[index]
            output_file='conversion_points.md'
        )


    @crew
    def crew(self) -> Crew:
        """Creates the Meetingpoints crew"""

        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
