from crewai import Task
from textwrap import dedent

class ClaimAdjudicationTasks:
    def adjudicate_claim_task(self, agent, claim_data, policy_details):
        return Task(
            description=dedent(f"""\
                Analyze the following medical claim and determine if it should be approved or denied 
                based on the provided policy details.

                **Claim Data**:
                {claim_data}

                **Policy Details**:
                {policy_details}

                **Instructions**:
                1. Check if the patient is covered.
                2. Check if the diagnosis code is covered under the policy.
                3. Check if the claim amount is within limits.
                4. Provide a final decision (APPROVE or DENY) with a clear reason.
                
                Your output should be a clear, concise report justifying the decision.
            """),
            agent=agent,
            expected_output="A claim adjudication report with status (APPROVE/DENY) and reasoning."
        )

    def evaluate_decision_task(self, agent, original_claim, original_policy):
        return Task(
            description=dedent(f"""\
                Review the adjudication decision made by the previous agent for the following claim:
                
                **Original Claim**:
                {original_claim}

                **Policy**:
                {original_policy}

                **Task**:
                Compare the agent's decision against the policy logic. 
                Did they correctly interpret the coverage? 
                Did they miss any exclusions?

                **Output Format**:
                Return a JSON object (without markdown code blocks) with the following keys:
                - "score": An integer from 0 to 10 (10 being perfect).
                - "feedback": A detailed explanation of why this score was given.
                - "correct_decision": What the decision should have been (APPROVE/DENY).
            """),
            agent=agent,
            expected_output="A JSON object containing score, feedback, and correct_decision."
        )
