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
- **Take-up today** (behaviour shares): the share of each sector using each strategy today, estimated from evidence of current behaviour without seeing the pay-offs

Pay-off (£m) = `weight × value_per_unit × improvement − private_cost`, where improvement is Δ signed towards the target. Negative pay-offs are allowed: they mark strategies an actor won't adopt without an incentive.

### 5. Strategic Analysis (10-15 seconds)

Analyses three representative strategies to show their economic attractiveness.

### 6. Simulation and incentive search (about a second; up to about 15 seconds with interactions)

- **Take-up** (`maths/choice.py`): each actor is a sector of many organisations, so incentives change the *share* of the sector using each strategy, not a single all-or-nothing choice. The share follows a logit model: `take_up[k] ∝ exp((pay-off[k] + constant[k] + incentive[k]) / τ)`. τ (£m) is how strongly the sector responds to money: a strategy worth τ more is chosen about 2.7 times as often.
- **Calibration to today**: τ is fitted so that the Step 4 pay-offs explain as much of today's take-up as they can; the part they don't explain (habit, rules, capacity, politics) is kept as a constant per strategy. So with no incentives today's take-up is the resting point and nothing drifts. Step 6 shows how much of each actor's behaviour the pay-offs explain; where take-up runs against the pay-offs, a default τ (the actor's pay-off range) is used and the actor is flagged.
- **Dynamics** (`maths/dynamics.py`): each round a quarter of every sector reconsiders. The metric starts at the baseline and moves as take-up shifts (`P = baseline + Σ Δ × (take-up − take-up₀)`).
- **Incentive search** (`maths/optimiser.py`): incentives are paid by HM Treasury in proportion to take-up (a sector where 60% adopts receives 60% of the offer), so a package's cost is its expected spend once take-up has settled. The optimiser finds the least spend whose settled metric reaches the target, using SLSQP (scipy) with exact gradients from autograd and several starting points. On small problems it matches or beats a brute-force grid search.
- **Verification**: the simulation is re-run with the package to confirm the target is reached.
- **Output**: the recommended package (offer, take-up today and with the package, expected payment per actor), each actor's responsiveness and how well its pay-offs explain today's behaviour, and charts of the metric over time, the cost of closing more of the gap, and take-up by actor.

### 7. Uncertainty check (included in step 6)

The estimates are guesses, so `maths/uncertainty.py` re-runs the model 1,000 times (400 with interactions). Each run draws Δ effects and costs from their low–high ranges (triangular distribution), the value per unit from its range, actor weights with ±10% noise, and each actor's responsiveness τ anywhere from half to double, since today's behaviour says little about it. Every draw is calibrated to today's take-up, so none drifts without incentives. It reports:

- how often the target is reached with the recommended package, and where the metric settles
- each actor's take-up of its encouraged strategy across draws
- a **robust package**: the cheapest one found that reaches the target in at least 90% of draws. Candidates are the recommended package scaled up and packages optimised for a stretched target; each is fitted on half the draws and tested on the other half. It is a good package rather than a proven optimum.

The success rates hold under the model's assumptions, with errors drawn independently; they are not real-world probabilities.

### 8. Interactions between actors

Step 4 also asks the LLM for the most important interactions between different actors' strategies (up to 12, each with a range and a rationale):

- **Pay-off interactions** (£m): one actor's choice makes another's strategy more or less attractive (shared infrastructure, referrals, competition for the same budget).
- **Joint effects** (metric units): two strategies together move the metric by more (or less) than their separate effects.

Pay-off interactions enter each sector's take-up through its pay-offs, and calibration allows for them, so the system still rests at today's take-up. The optimiser then differentiates at the resting point using the implicit function theorem, which is exact and much faster than differentiating every simulated round. With strong interactions the system can have more than one resting point; Step 6 checks from several starting points and warns if where it settles depends on where it starts. The uncertainty check also varies interaction strengths. Interactions can be switched off in Step 6 to compare.

## Technical Architecture

### Backend

- **Flask** web framework
- **Claude** (Sonnet 5.5, via the Anthropic Python SDK) for AI inference, with structured output and web search for current UK data
- **Pydantic** for data validation and parsing
- **Pandas/NumPy** for mathematical calculations
- **autograd** and **SciPy** for the incentive optimiser's gradients and solver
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

They check the pay-off formula, that calibration leaves today's take-up unchanged without incentives and recovers a known responsiveness, the dynamics, the gradients at the resting point, that the optimiser matches or beats a brute-force grid search (with and without interactions), that recommended packages reach the target when simulated, and that the robust package holds on unseen draws. They also check that runs save and load without change.

`tests/fixtures/overcrowding_run.json` is the simulation input of a real run (prison overcrowding, 25% to 10% over 8 years). A test re-analyses it and compares the headline results with `tests/fixtures/overcrowding_baseline.json`, so any change to the results is noticed. After an intended change to the method, record the new results with:

```bash
python -m tests.test_runs --update-baseline
```

`tests/methodology_findings.py` measures the method's known limitations (for example how often the cheapest package reaches the target under uncertainty) so changes to the methodology can be compared before and after. The results under the original method are in `tests/fixtures/findings_baseline.txt`, and under the calibrated take-up model in `tests/fixtures/findings_phase1.txt`.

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

- **Logit take-up**: Each sector splits between strategies according to pay-offs plus incentives, calibrated to today's behaviour
- **Multi-actor modeling**: Complex systems with diverse stakeholder incentives
- **Payoff calculations**: Balancing social benefits against private costs
- **Weight-based preferences**: Actors value outcomes differently

## Project Status

Current version focuses on initial system modeling and payoff analysis. Future development may include:

- Full evolutionary simulation over multiple epochs
- Incentive design and policy intervention modeling
- Sensitivity analysis and robustness testing
- Enhanced visualization and reporting
