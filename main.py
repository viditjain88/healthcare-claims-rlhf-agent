import json
from crewai import Crew
from agents import ClaimAdjudicationAgents
from tasks import ClaimAdjudicationTasks

def run_fine_tuning_generation():
    # 1. Instantiate Agents
    agents = ClaimAdjudicationAgents()
    adjudicator = agents.claim_adjudicator()
    evaluator = agents.quality_assurance_evaluator()

    # 2. Instantiate Tasks
    tasks = ClaimAdjudicationTasks()

    # Sample Data (In a real scenario, this would load from a database or CSV)
    samples = [
        {
            "id": "CLM001",
            "claim": {
                "patient_id": "P123",
                "diagnosis_code": "J01.90 (Acute sinusitis)",
                "procedure_code": "99213 (Office visit)",
                "amount": 150.00,
                "date": "2023-10-01"
            },
            "policy": {
                "policy_id": "POL-A",
                "coverage_start": "2023-01-01",
                "coverage_end": "2023-12-31",
                "covered_diagnosis": ["J01.90", "R05"],
                "copay": 20.00,
                "max_amount_per_visit": 200.00
            }
        },
        {
            "id": "CLM002",
            "claim": {
                "patient_id": "P456",
                "diagnosis_code": "S82.8 (Fracture of ankle)",
                "procedure_code": "27786 (Treatment of ankle fracture)",
                "amount": 5000.00,
                "date": "2023-10-05"
            },
            "policy": {
                "policy_id": "POL-B",
                "coverage_start": "2023-01-01",
                "coverage_end": "2023-12-31",
                "covered_diagnosis": ["J01.90"], # Fracture not covered
                "copay": 50.00,
                "max_amount_per_visit": 1000.00
            }
        }
    ]

    dataset = []

    print("Starting Reinforcement Data Generation Loop...\n")

    for sample in samples:
        claim_str = json.dumps(sample["claim"], indent=2)
        policy_str = json.dumps(sample["policy"], indent=2)

        print(f"--- Processing Claim {sample['id']} ---")

        # Create Tasks
        task1 = tasks.adjudicate_claim_task(adjudicator, claim_str, policy_str)
        task2 = tasks.evaluate_decision_task(evaluator, claim_str, policy_str)

        # Create Crew
        crew = Crew(
            agents=[adjudicator, evaluator],
            tasks=[task1, task2],
            verbose=True
        )

        # Run Crew
        result = crew.kickoff()

        # The result of the crew is typically the output of the last task.
        # However, for fine-tuning, we ideally want the output of the Adjudicator
        # and the Feedback of the Evaluator.
        
        # CrewAI doesn't easily expose intermediate outputs in the final return 
        # unless we parse logs or use a callback. 
        # But since we defined the tasks sequentially, we can try to rely on the final output
        # (which is the evaluation) and hopefully it contains enough info, 
        # or we assume the 'result' is the evaluation.
        
        # Ideally, we capture the adjudicator's output. 
        # A simple hack in this script without callbacks is to trust the Evaluator 
        # to quote the decision, or we can look at `task1.output.result` if available in newer CrewAI versions.
        
        # Let's try to access task outputs directly from the task objects after execution.
        try:
            adjudicator_output = task1.output.raw if hasattr(task1, 'output') else "N/A"
            evaluator_output = task2.output.raw if hasattr(task2, 'output') else str(result)
        except Exception as e:
            print(f"Error extracting task outputs: {e}")
            adjudicator_output = "Error"
            evaluator_output = str(result)

        # Construct Data Point for Fine Tuning
        data_point = {
            "prompt": f"Adjudicate this claim based on policy:\nClaim: {claim_str}\nPolicy: {policy_str}",
            "completion": adjudicator_output,
            "evaluation": evaluator_output,
            "claim_id": sample["id"]
        }
        
        dataset.append(data_point)
        print(f"Completed {sample['id']}\n")

    # Save to file
    output_file = "fine_tuning_dataset.jsonl"
    with open(output_file, "w") as f:
        for entry in dataset:
            f.write(json.dumps(entry) + "\n")
    
    print(f"Data generation complete. Saved {len(dataset)} examples to {output_file}.")
    print("This dataset can now be used to fine-tune the Gemma model using DPO or SFT.")

if __name__ == "__main__":
    run_fine_tuning_generation()
