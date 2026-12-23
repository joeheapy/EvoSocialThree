from typing import List
from pydantic import BaseModel, Field, validator

from api.claude import structured_call, describe_error

# Define a dedicated Strategy model for better validation
class Strategy(BaseModel):
    id: str = Field(description="Strategy ID in the format '[actorID-index]' (e.g., 'CG-1')")
    description: str = Field(description="Brief description of the strategy")
    commitment_level: str = Field(description="Level of commitment: 'High', 'Medium', or 'Low'")

class ActorEntry(BaseModel):
    sector: str = Field(description="The sector the organisation belongs to.")
    role_in_alleviating_child_poverty: str = Field(description="Their specific role in alleviating the described problem.")
    actor_index: str = Field(description="Index in the format 'g=n' where n is a sequential number starting from 1.")
    actor_id: str = Field(description="A two-character ID inferred from the sector name (e.g., 'CG' for 'Central Government').")
    strategies: List[Strategy] = Field(description="Three evolutionary strategies for this actor, with varying levels of commitment.")

    @validator('strategies')
    def validate_strategies(cls, strategies):
        if len(strategies) != 3:
            raise ValueError("Each actor must have exactly 3 strategies")
        # Check strategy IDs match pattern and have correct commitment levels
        for i, strategy in enumerate(strategies):
            if not strategy.id.startswith(strategies[0].id.split('-')[0]):
                raise ValueError(f"Strategy ID prefix must match actor ID")
        return strategies

class ActorsTable(BaseModel):
    actors: List[ActorEntry] = Field(description="A list of key UK organisations and actors relevant to the problem.")

def infer_actors_from_problem(problem_description: str) -> ActorsTable | None:
    """
    Uses Claude to infer actors from a problem description.
    Returns an ActorsTable object or None if an error occurs.
    """
    try:
        prompt_template = """
        You are an expert in UK social issues, organisational structures, and Evolutionary Game Theory. Given the following problem description, identify AT LEAST 6 key UK organisations and actors that have a role in addressing this problem. Include a diverse range covering government, private sector, non-profit, and affected populations.

        Problem: "{problem_description}"

        For each actor, provide the following:
        1. The sector they belong to
        2. Their role in addressing the problem
        3. An index in the format 'g=n' where n is a sequential number starting from 1
        4. A two-character ID derived from the sector name (e.g., 'CG' for 'Central Government')
        5. A commitment level indicating how strongly they value improvement in the outcome: high, medium, or low.
        5. Three GENERIC evolutionary strategies representing different approaches to the system, following this structure:

        Strategy 1: High commitment/investment approach
              - id: [actorID-1] (e.g., 'CG-1')
              - description: 
              - commitment_level:
           
           b. Strategy 2: Moderate commitment/investment approach
              - id: [actorID-2] (e.g., 'CG-2')
              - description: 
              - commitment_level: 
           
           c. Strategy 3: Minimal commitment/investment approach
              - id: [actorID-3] (e.g., 'CG-3')
              - description: 
              - commitment_level: 

        IMPORTANT STRATEGY GUIDELINES:
        - Strategies should represent GENERAL APPROACHES rather than specific implementations
        - Focus on cooperation levels, resource allocation patterns, or engagement styles
        - Each strategy should represent a fundamentally different behavioral pattern, not just different intensities of the same approach
        - Describe strategies in terms of how actors engage with the entire system rather than specific solutions

        Examples of generic strategies in evolutionary game theory:
        - Full cooperation vs. selective cooperation vs. non-cooperation
        - Proactive system-wide investment vs. reactive targeted intervention vs. minimal compliance
        - Information sharing vs. selective disclosure vs. information withholding
        - Long-term system focus vs. medium-term balanced approach vs. short-term self-interest

        IMPORTANT: 
        - You MUST identify AT LEAST 6 different actors/sectors
        - Each actor must have an id in the format [actorID-1] (e.g., 'CG-1')
        - Each actor MUST have EXACTLY THREE strategies
        - Each strategy MUST include an id, description, and commitment_level
        - Use UK English spellings. 

        Include these key sectors IF relevant to the problem: Central Government, Local Authorities, Social Investors, Justice System, Charities/NGOs, Private Sector, Healthcare Providers, Affected Populations.

        """

        print("\n--- CALLING CLAUDE FOR ACTOR INFERENCE ---")
        print(f"Problem: {problem_description}")

        actors_table_data = structured_call(
            prompt_template.format(problem_description=problem_description),
            ActorsTable,
        )

        # Validate minimum number of actors
        if len(actors_table_data.actors) < 6:
            print(f"Error: Only {len(actors_table_data.actors)} actors were identified. At least 6 are required.")
            return None

        print("--- CLAUDE RESPONSE (PARSED) ---")
        print(actors_table_data)
        print("--------------------------------\n")
        return actors_table_data

    except Exception as e:
        print(f"Error during actor inference: {describe_error(e)}")
        import traceback
        traceback.print_exc()
        return None
