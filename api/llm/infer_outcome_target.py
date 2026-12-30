from typing import List, Literal, Optional, Union
import anthropic
from pydantic import BaseModel, Field, validator, ValidationError
from config import SOURCES_OF_UK_SOCIAL_DATA
from api.claude import structured_call, describe_error

# Define the Pydantic model for the outcome target
class OutcomeTarget(BaseModel):
    metric_name: str = Field(description="A concise label for the outcome")
    from_value: Union[float, int] = Field(description="The current baseline level (number)")
    from_unit: str = Field(description="The unit or population the baseline refers to")
    to_value: Union[float, int] = Field(description="The desired level after intervention (number)")
    to_unit: str = Field(description="The same unit/population, phrased consistently with from_unit")
    timeframe_years: int = Field(description="Number of years to reach the target")
    metric_type: Literal["rate", "count", "money", "index", "other"] = Field(
        default="other",
        description="What kind of number the metric is: 'rate' for a percentage or proportion, "
                    "'count' for a number of people or events, 'money' for £, 'index' for a score")
    lower_bound: Optional[float] = Field(
        default=None, description="The lowest value the metric can take, e.g. 0 for a rate or count; null if none")
    upper_bound: Optional[float] = Field(
        default=None, description="The highest value the metric can take, e.g. 100 for a percentage; null if none")
    rationale: str = Field(description="1-2 sentences on why the target level and timeframe are ambitious yet plausible")
    sources: List[str] = Field(description="List of sources or references used for baseline data and target setting")

    @validator('from_value', 'to_value')
    def validate_numeric_values(cls, v):
        """Ensure values are proper numbers"""
        if isinstance(v, str):
            try:
                # Remove common formatting characters
                clean_value = v.replace(',', '').replace('%', '').replace('£', '').replace('$', '')
                return float(clean_value)
            except ValueError:
                raise ValueError(f"Cannot convert '{v}' to a number")
        return float(v)

class OutcomeTargets(BaseModel):
    targets: List[OutcomeTarget] = Field(description="Three measurable outcome targets for the problem")

    @validator('targets')
    def validate_targets_count(cls, targets):
        if len(targets) != 3:
            raise ValueError(f"Must have exactly 3 targets, got {len(targets)}")
        return targets

def infer_outcome_targets_from_problem(problem_description: str) -> OutcomeTargets | None:
    """
    Uses Claude to infer outcome targets from a problem description.
    Returns an OutcomeTargets object or None if an error occurs.
    """

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            print(f"\n--- ATTEMPT {attempt + 1} OF {max_attempts} ---")
            
            prompt_template = """
            TASK: Analyse the following problem description, then draft three measurable outcome targets that a realistic national or city-level programme could aim for. Search the web for the most recent and authoritative baseline data.

            PROBLEM: {problem_description}

            REQUIREMENTS:
            1. Create exactly 3 different outcome targets.
            2. There must be a measureable difference between the from_value and to_value.
            3. Focus on different aspects or scales of the problem (national vs regional vs local data, different demographic breakdowns, alternative measurement approaches).
            4. Use actual numbers (not strings) for all numeric values.
            5. Search for DIFFERENT data sources and metrics each time - vary your search terms and explore alternative measures.
            6. Look for regional variations, different time periods, or alternative methodologies.
            7. Search for the most current statistics available (2023-2025 data preferred).
            8. Each source must include exact title, publication year, organization, and URL.

            For each target, provide EXACTLY the following fields:
            • metric_name: A concise label for the outcome
            • from_value: Current baseline level (as a number, not string)
            • from_unit: Unit or population description
            • to_value: Target level after intervention (as a number, not string)  
            • to_unit: Same unit phrasing as from_unit
            • timeframe_years: Number of years to reach target (integer 1-20)
            • metric_type: "rate" (a percentage or proportion), "count" (people or events), "money" (£), "index" (a score) or "other"
            • lower_bound: The lowest value the metric can possibly take (for example 0 for a rate or count), or null if there is none
            • upper_bound: The highest value the metric can possibly take (for example 100 for a percentage), or null if there is none
            • rationale: 1-2 sentences explaining why target is ambitious yet achievable
            • sources: Array of source references with titles, organizations, and years

            SEARCH PRIORITY: Focus on official UK sources: {sources_of_uk_social_data}

            IMPORTANT: from_value and to_value must NEVER BE THE SAME.
            """

            print(f"Problem: {problem_description}")

            outcome_targets_data = structured_call(
                prompt_template.format(
                    problem_description=problem_description,
                    sources_of_uk_social_data=SOURCES_OF_UK_SOCIAL_DATA,
                ),
                OutcomeTargets,
                web_search=True,
            )

            # Validate the result
            if not outcome_targets_data or not hasattr(outcome_targets_data, 'targets'):
                raise ValueError("Invalid response structure - no targets found")
            
            if len(outcome_targets_data.targets) != 3:
                raise ValueError(f"Expected 3 targets, got {len(outcome_targets_data.targets)}")
            
            # Additional validation for each target
            for i, target in enumerate(outcome_targets_data.targets):
                if not all([
                    hasattr(target, 'metric_name') and target.metric_name,
                    hasattr(target, 'from_value') and target.from_value is not None,
                    hasattr(target, 'to_value') and target.to_value is not None,
                    hasattr(target, 'timeframe_years') and target.timeframe_years,
                    hasattr(target, 'sources') and target.sources
                ]):
                    raise ValueError(f"Target {i+1} missing required fields")
            
            print("--- SUCCESSFUL PARSING ---")
            print(f"Successfully parsed {len(outcome_targets_data.targets)} targets")
            for i, target in enumerate(outcome_targets_data.targets):
                print(f"Target {i+1}: {target.metric_name}")
                print(f"  From: {target.from_value} {target.from_unit}")
                print(f"  To: {target.to_value} {target.to_unit}")
                print(f"  Timeframe: {target.timeframe_years} years")
                print(f"  Sources: {len(target.sources)} provided")
            print("---------------------------\n")
            
            return outcome_targets_data
            
        except ValidationError as e:
            print(f"Validation error on attempt {attempt + 1}: {e}")
            if attempt == max_attempts - 1:
                print("All validation attempts failed")
                return None
            continue
            
        except anthropic.APIError as e:
            # Auth, billing and connection problems won't fix themselves on retry
            print(f"Claude API error: {describe_error(e)}")
            return None

        except Exception as e:
            print(f"Error on attempt {attempt + 1}: {describe_error(e)}")
            if attempt == max_attempts - 1:
                print("All attempts failed")
                import traceback
                traceback.print_exc()
                return None
            continue
    
    return None