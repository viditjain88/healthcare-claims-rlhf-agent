from crewai import Agent
from langchain_community.chat_models import ChatOllama

class ClaimAdjudicationAgents:
    def __init__(self):
        # Initialize the Ollama model. 
        # Make sure 'gemma' is pulled in your local ollama instance: `ollama pull gemma`
        self.llm = ChatOllama(model="gemma", temperature=0.2)

    def claim_adjudicator(self):
        return Agent(
            role='Senior Healthcare Claim Adjudicator',
            goal='Accurately adjudicate medical claims based on policy details and patient history.',
            backstory=(
                "You are an expert medical claim adjudicator with decades of experience. "
                "Your job is to review claim details, check them against the policy coverage, "
                "and decide whether to approve or deny the claim. You are precise, "
                "analytical, and fair."
            ),
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

    def quality_assurance_evaluator(self):
        return Agent(
            role='Quality Assurance Specialist',
            goal='Evaluate the claim adjudication decision for accuracy and compliance.',
            backstory=(
                "You are a strict Quality Assurance specialist in a healthcare insurance company. "
                "You review the decisions made by adjudicators. You check if the policy rules "
                "were applied correctly. You provide a score (0 to 10) and detailed feedback "
                "on how the decision could be improved. Your feedback is used to train "
                "junior adjudicators."
            ),
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )
