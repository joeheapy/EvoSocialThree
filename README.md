# EvoSocialThree

A computational policymaking simulator that uses evolutionary game theory to model and analyse social problems in the UK. The web application helps policymakers understand complex social systems by identifying key actors, calculating strategic payoffs, and predicting behavioral outcomes.

## What It Does

EvoSocialThree transforms complex social problems into game-theoretic models to reveal:

- Which actors have the most influence on outcomes
- What strategies are economically attractive to different players
- How actors are likely to behave given current incentives
- Where policy interventions might be most effective

## How It Works

The application follows an evolutionary game theory workflow:

### 1. Problem Definition

Users input a description of a UK social problem (default examples include child poverty, prison overcrowding, homelessness, housing quality, and NHS strain from aging population).

### 2. Actor Identification (10-15 seconds)

AI analyzes the problem and identifies at least 6 key actors across sectors:

- Central Government
- Local Authorities
- Private Sector
- Social Investors
- Healthcare Providers
- Charities/NGOs
- Affected Populations

Each actor gets three evolutionary strategies representing different commitment levels (High/Medium/Low).

### 3. Outcome Targets (8-10 seconds)

The system proposes three measurable outcome targets that can track progress toward solving the problem. Users select one target to drive the simulation.

### 4. Payoff Calculation (40-50 seconds)

All estimates are in real units, so pay-offs and incentives read as money. The LLM estimates:

- **Value per unit**: the social value (£m) of improving the target metric by one unit
- **Δ-effect**: change in the metric, in its own units, if the actor fully adopts the strategy (with a low–high range)
- **Private cost**: cost to the actor in £m over the timeframe, including monetised political cost (with a range)
- **Weight** (0–1): how much of the social value the actor actually counts in its decisions
- **Behaviour shares**: how the actor splits its effort across strategies today

Pay-off (£m) = `weight × value_per_unit × improvement − private_cost`, where improvement is Δ signed towards the target. Negative pay-offs are allowed: they mark strategies an actor won't adopt without an incentive.

### 5. Strategic Analysis (10-15 seconds)

Analyses three representative strategies to show their economic attractiveness.

### 6. Simulation and incentive search (2-5 seconds)

- **Dynamics** (`simulation.py`): replicator dynamics with fixed pay-offs. The metric starts at the baseline and moves as actors shift effort (`P = baseline + Σ Δ × (share − share₀)`). Each actor converges on its highest-pay-off strategy.
- **Incentive search** (`maths/incentives.py`): because the system settles with each actor on its best strategy, the cost of making any strategy win is known exactly (the pay-off gap to the actor's best alternative plus a small margin). Finding the cheapest combination that closes the gap is a multiple-choice knapsack problem, solved exactly with a Pareto-front dynamic programme. Next-cheapest packages are listed when the problem is small enough to enumerate.
- **Verification**: the simulation is re-run with the recommended incentives to confirm the target is reached.
- **Output**: where the system settles without intervention, the recommended package (incentive per actor), alternatives, and charts of the metric over time, the cost of progress, and strategy shares.

### 7. Uncertainty check (included in step 6)

The LLM's numbers are guesses, so `maths/uncertainty.py` re-runs the model 2,000 times. Each run draws Δ effects and costs from their low–high ranges (triangular distribution), the value per unit from its range, and actor weights with ±10% noise. Because each actor settles on its best strategy, where the system ends up in each draw is calculated exactly. It reports:

- how often the target is reached with no incentives, and with the recommended package
- how reliably each actor switches to the strategy it is paid to adopt
- the spread of the cheapest package's cost if the true numbers were known
- a **robust package**: the cheapest one found that reaches the target in at least 90% of draws. Incentives are fitted on half the draws and tested on the other half. It comes from a search, so it is a good package rather than a proven optimum.

### 8. Interactions between actors

Step 4 also asks the LLM for the most important interactions between different actors' strategies (up to 12, each with a range and a rationale):

- **Pay-off interactions** (£m): one actor's choice makes another's strategy more or less attractive (shared infrastructure, referrals, competition for the same budget).
- **Joint effects** (metric units): two strategies together move the metric by more (or less) than their separate effects.

With interactions, each actor's best strategy depends on what the others do, so the exact search no longer applies. Step 6 then switches to a **gradient optimiser** (`maths/dynamic_optimiser.py`): the simulation (`maths/dynamics.py`, written with `autograd.numpy`) is differentiated end to end, and Adam tunes the incentives to minimise expected spend while reaching the target within 100 rounds and holding it once settled. It starts from the exact no-interaction answer, then drops unneeded offers and trims the package. It finds a good package, not a guaranteed cheapest one. The uncertainty check also varies interaction strengths and fits its robust package with the same optimiser across draws. Interactions can be switched off in Step 6 to compare with the exact result.

## Technical Architecture

### Backend

- **Flask** web framework
- **Claude** (Sonnet 5.5, via the Anthropic Python SDK) for AI inference, with structured output and web search for current UK data
- **Pydantic** for data validation and parsing
- **Pandas/NumPy** for mathematical calculations
- **autograd** for gradients through the simulation when actors interact
- Modular API structure for different analysis steps

### Key Components

- `main.py`: Flask application with routing and state management
- `api/claude.py`: shared helper that calls Claude and returns validated Pydantic objects
- `api/llm/`: AI inference modules for each analysis step
- `maths/`: Mathematical algorithms for payoff calculations
- `templates/`: HTML templates with component-based structure
- `config.py`: Configuration and default problem definitions

### Data Models

The application uses structured Pydantic models:

- `ActorEntry`: Represents organizations with strategies
- `Strategy`: Individual strategic options with payoff data
- `OutcomeTarget`: Measurable system objectives
- Analysis response models for each step

## Getting Started

### Prerequisites

- Python 3.10+
- A Claude Console account with API credit (https://platform.claude.com)

### Installation

```bash
# Clone the repository
git clone [repository-url]
cd EvoSocial3

# Install dependencies
pip install -r requirements.txt

# Sign in to the Claude Console (browser sign-in, no key to create)
brew install anthropics/tap/ant
ant auth login
```

Or, instead of signing in, put an API key from the Console in `.env`:

```bash
echo "ANTHROPIC_API_KEY=your_key_here" > .env
```

To change the model, edit `MODEL` in `api/claude.py`.

### Running the Application

```bash
python main.py
```

The application will automatically open in your browser at `http://localhost:5001`.

### Running the Tests

The tests check the methodology on seeded random problems and need no API calls or extra packages:

```bash
python -m unittest discover tests -v
```

They check the pay-off formula, the dynamics, that the exact search matches a brute-force search, that recommended packages reach the target when simulated, that the robust package holds on unseen draws, and that the gradient optimiser stays close to an enumeration benchmark when actors interact. They also check that runs save and load without change.

`tests/fixtures/overcrowding_run.json` is the simulation input of a real run (prison overcrowding, 25% to 10% over 8 years). A test re-analyses it and compares the headline results with `tests/fixtures/overcrowding_baseline.json`, so any change to the results is noticed. After an intended change to the method, record the new results with:

```bash
python -m tests.test_runs --update-baseline
```

`tests/methodology_findings.py` measures the method's known limitations (for example how often the cheapest package reaches the target under uncertainty) so changes to the methodology can be compared before and after. The results before the methodology changes are in `tests/fixtures/findings_baseline.txt`.

```bash
python -m tests.methodology_findings          # random problems and the saved real run (about a minute)
python -m tests.methodology_findings --live   # also re-analyse the run held by the app on port 5001
```

### Saving and Loading Runs

The app keeps the current run in memory, so restarting it loses the run. Use **Save run** in Step 1 to download everything the six steps produced as a JSON file, and **Load run** to bring it back later. If the charts of a saved simulation have since been replaced, the simulation is cleared on loading; run it again to get the same results.

## Use Cases

This tool is designed for:

- **Policy analysts** modeling complex social interventions
- **Government departments** evaluating strategy effectiveness
- **Researchers** studying multi-actor social systems
- **NGOs** understanding ecosystem dynamics
- **Academic** evolutionary game theory applications

## Example Analysis Flow

1. **Input**: "UK's ageing population is straining the NHS..."
2. **Actors**: Central Government, NHS Trusts, Private Healthcare, Local Authorities, etc.
3. **Target**: "Reduce NHS waiting times by 15%"
4. **Strategies**: Each actor gets High/Medium/Low commitment options
5. **Results**: Payoff matrix showing which strategies are economically attractive

## Mathematical Foundation

The system implements evolutionary game theory principles:

- **Replicator dynamics**: Strategies with higher payoffs gain adoption share
- **Multi-actor modeling**: Complex systems with diverse stakeholder incentives
- **Payoff calculations**: Balancing social benefits against private costs
- **Weight-based preferences**: Actors value outcomes differently

## Project Status

Current version focuses on initial system modeling and payoff analysis. Future development may include:

- Full evolutionary simulation over multiple epochs
- Incentive design and policy intervention modeling
- Sensitivity analysis and robustness testing
- Enhanced visualization and reporting
