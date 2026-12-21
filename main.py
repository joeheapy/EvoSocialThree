import webbrowser
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
import os
from dotenv import load_dotenv
import html
from config import DEFAULT_PROBLEM_TEXT
from api.openai.infer_actors import infer_actors_from_problem
from api.openai.infer_outcome_target import infer_outcome_targets_from_problem
import json
from routes_simulation import sim_bp

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
app.register_blueprint(sim_bp)

# Add custom Jinja2 filter for number formatting
@app.template_filter('format_number')
def format_number(value):
    """Format numbers with commas and handle percentages"""
    try:
        # Convert to float if it's a string
        num = float(value)
        
        # Check if it's a percentage (between 0-100 and likely represents a percentage)
        # You might want to adjust this logic based on your data
        if 0 <= num <= 100 and '.' in str(value):
            return f"{num:.1f}"
        else:
            # Format with commas for thousands
            return f"{num:,.0f}"
    except (ValueError, TypeError):
        return str(value)

@app.template_filter('num')
def num(value, signed=False):
    """Readable number: thousands separators, ~3 significant figures for small values."""
    if value is None:
        return 'n/a'
    try:
        v = float(value) + 0.0  # + 0.0 turns -0.0 into 0.0
    except (ValueError, TypeError):
        return str(value)
    if v == 0:
        return '0'
    sign = '+' if signed else ''
    if abs(v) >= 100:
        return f"{v:{sign},.0f}"
    if abs(v) >= 1:
        return f"{v:{sign},.1f}"
    return f"{v:{sign}.3g}"

# Store form results (in a real app, you'd use a database)
results = {
    'problem': DEFAULT_PROBLEM_TEXT,
    'problem_submitted': False,
    'actors_table': None,
    'actors_table_error': False,
    'outcome_targets': None,
    'outcome_targets_error': False,
    'system_objective_selected': False,
    'selected_objective_index': None,
    'payoffs_table': None,
    'payoffs_table_error': False,
    'payoffs_analysis': None,
    'payoffs_analysis_error': False,
    'simulation_results': None,  # NEW: Store simulation results
    'simulation_error': False    # NEW: Store simulation error state
}

@app.route('/', methods=['GET'])
def hello_world():
    return render_template('index.html', results=results, DEFAULT_PROBLEM_TEXT=DEFAULT_PROBLEM_TEXT)

@app.route('/submit', methods=['POST'])
def submit_problem():
    if request.method == 'POST':
        # Get the problem description from the form
        problem = request.form.get('problem', '')

        # Print the problem to the terminal
        print("\n--- SUBMITTED PROBLEM ---")
        print(problem)
        print("------------------------\n")
        
        # Store the problem in our results dictionary and reset all analysis results
        results['problem'] = problem
        results['problem_submitted'] = True
        results['actors_table'] = None
        results['actors_table_error'] = False
        results['outcome_targets'] = None
        results['outcome_targets_error'] = False
        results['system_objective_selected'] = False
        results['selected_objective_index'] = None
        results['payoffs_table'] = None
        results['payoffs_table_error'] = False
        results['payoffs_analysis'] = None
        results['payoffs_analysis_error'] = False
        results['simulation_results'] = None
        results['simulation_error'] = False
        
        # Redirect to the home page to display the form results
        return redirect(url_for('hello_world'))

@app.route('/reset', methods=['POST'])
def reset_app():
    """Reset the entire application to initial state"""
    print("\n--- RESETTING APPLICATION ---")
    
    # Reset all results to initial state
    results['problem'] = DEFAULT_PROBLEM_TEXT
    results['problem_submitted'] = False
    results['actors_table'] = None
    results['actors_table_error'] = False
    results['outcome_targets'] = None
    results['outcome_targets_error'] = False
    results['system_objective_selected'] = False
    results['selected_objective_index'] = None
    results['payoffs_table'] = None
    results['payoffs_table_error'] = False
    results['payoffs_analysis'] = None
    results['payoffs_analysis_error'] = False
    results['simulation_results'] = None  # NEW
    results['simulation_error'] = False   # NEW
    
    print("Application reset to initial state")
    print("--------------------------------\n")
    
    # Redirect to home page
    return redirect(url_for('hello_world'))

@app.route('/analyze_actors', methods=['POST'])
def analyze_actors():
    """Endpoint specifically for analyzing actors"""
    problem = results.get('problem', '')
    if problem:
        print("\n--- ANALYZING ACTORS ---")
        actors_data = infer_actors_from_problem(problem)
        if actors_data:
            results['actors_table'] = actors_data
            results['actors_table_error'] = False
        else:
            results['actors_table_error'] = True
    
    return redirect(url_for('hello_world') + '#step-2-actors-analysis')

@app.route('/analyze_outcome_targets', methods=['POST'])
def analyze_outcome_targets():
    """Endpoint specifically for analyzing outcome targets"""
    problem = results.get('problem', '')
    if problem:
        print("\n--- ANALYZING OUTCOME TARGETS ---")
        outcome_targets_data = infer_outcome_targets_from_problem(problem)
        if outcome_targets_data:
            results['outcome_targets'] = outcome_targets_data
            results['outcome_targets_error'] = False
        else:
            results['outcome_targets_error'] = True
    
    return redirect(url_for('hello_world') + '#step-3-outcome-targets')


@app.route('/select_objective', methods=['POST'])
def select_objective():
    """Endpoint for selecting system objective"""
    objective_index = request.form.get('objective_index')
    if objective_index is not None:
        print(f"\n--- SELECTING SYSTEM OBJECTIVE {objective_index} ---")
        results['system_objective_selected'] = True
        results['selected_objective_index'] = int(objective_index)
        # Reset payoffs and analysis when objective changes
        results['payoffs_table'] = None
        results['payoffs_table_error'] = False
        results['payoffs_analysis'] = None
        results['payoffs_analysis_error'] = False
        results['simulation_results'] = None
        results['simulation_error'] = False
        print(f"System objective {objective_index} selected")
    
        return redirect(url_for('hello_world') + '#step-4-payoffs')


class PayoffsContainer:
    """Payoff results for the templates: actors plus problem-level values."""
    def __init__(self, actors, value_per_unit_gbp_m=None, value_rationale="", objective=None,
                 value_per_unit_low=None, value_per_unit_high=None):
        self.actors = actors
        self.value_per_unit_gbp_m = value_per_unit_gbp_m
        self.value_per_unit_low = value_per_unit_low
        self.value_per_unit_high = value_per_unit_high
        self.interactions = []   # filled by the interactions step
        self.value_rationale = value_rationale
        self.objective = objective or {}


def _selected_objective():
    """The selected outcome target as a dict, or None if none is selected."""
    idx = results.get('selected_objective_index')
    targets = results.get('outcome_targets')
    if idx is None or not targets:
        return None
    try:
        t = targets.targets[idx]
    except (IndexError, AttributeError):
        return None
    return {
        'metric_name': t.metric_name,
        'unit': t.from_unit,
        'baseline': float(t.from_value),
        'target': float(t.to_value),
        'timeframe_years': t.timeframe_years,
    }


def _payoff_inference_steps():
    """
    Infer payoffs then behaviour shares and store them in results.
    Generator: yields (message, percent) progress updates and returns an
    error message, or None on success.
    """
    if not results.get('actors_table'):
        return 'No actors data available'
    objective = _selected_objective()
    if not objective:
        return 'No outcome target selected'

    actors_json = json.dumps([actor.model_dump() for actor in results['actors_table'].actors], indent=2)
    problem = results.get('problem', '')

    yield 'Estimating effects, costs and weights in real units...', 25
    from api.openai.infer_payoffs import infer_payoffs
    payoffs = infer_payoffs(problem, actors_json, objective)
    if not payoffs:
        results['payoffs_table_error'] = True
        return 'Payoffs inference returned no data'

    results['payoffs_table'] = PayoffsContainer(
        payoffs.actors, payoffs.value_per_unit_gbp_m, payoffs.value_rationale, objective,
        payoffs.value_per_unit_low, payoffs.value_per_unit_high)
    results['payoffs_table_error'] = False
    results['simulation_results'] = None
    results['simulation_error'] = False

    yield 'Estimating current behaviour shares...', 70
    from api.openai.infer_behavior_shares import infer_behavior_shares
    try:
        results['payoffs_table'].actors = infer_behavior_shares(problem, payoffs.actors, epoch=0)
    except Exception as e:
        print(f"Error during behaviour shares inference: {e}; continuing with payoffs only")

    yield 'Estimating interactions between actors...', 85
    from api.openai.infer_interactions import infer_interactions
    try:
        results['payoffs_table'].interactions = infer_interactions(
            problem, results['payoffs_table'].actors, objective, payoffs.value_per_unit_gbp_m)
    except Exception as e:
        print(f"Error during interactions inference: {e}; continuing without interactions")
    return None


# GET is used by EventSource (streaming); POST is the plain form fallback
@app.route('/infer_payoffs', methods=['GET', 'POST'])
def infer_payoffs():
    if request.method == 'GET':
        return infer_payoffs_stream()
    return infer_payoffs_non_stream()


def _drive(steps, on_progress=lambda message, pct: None):
    """Run a progress generator to completion; return its error message (or None)."""
    try:
        while True:
            on_progress(*next(steps))
    except StopIteration as done:
        return done.value
    except Exception as e:
        return str(e)


def infer_payoffs_stream():
    def generate():
        def event(payload):
            return f"data: {json.dumps(payload)}\n\n"

        yield event({'status': 'starting', 'message': 'Initialising payoff calculations...'})
        steps = _payoff_inference_steps()
        while True:
            try:
                message, pct = next(steps)
            except StopIteration as done:
                error = done.value
                break
            except Exception as e:
                error = str(e)
                break
            yield event({'status': 'progress', 'message': message, 'progress': pct})
        if error:
            results['payoffs_table_error'] = True
            yield event({'status': 'error', 'message': error})
        else:
            yield event({'status': 'complete', 'message': 'Payoffs calculation complete!', 'progress': 100})

    return Response(generate(), mimetype='text/event-stream')


def infer_payoffs_non_stream():
    error = _drive(_payoff_inference_steps())
    if error:
        print(f"Payoffs inference failed: {error}")
        results['payoffs_table_error'] = True
    return redirect(url_for('hello_world') + '#step-4-payoffs')



@app.route('/analyze_payoffs', methods=['POST'])
def analyze_payoffs():
    """Endpoint for generating payoff analysis"""
    print(f"DEBUG: payoffs_table exists: {bool(results.get('payoffs_table'))}")
    print(f"DEBUG: payoffs_table has actors: {bool(results.get('payoffs_table') and results.get('payoffs_table').actors)}")
    
    if results.get('payoffs_table') and results.get('payoffs_table').actors:
        try:
            print(f"\n--- ANALYZING PAYOFF PATTERNS ---")
            print(f"DEBUG: Number of actors: {len(results['payoffs_table'].actors)}")
            
            from api.openai.analyze_payoffs import analyze_payoffs as analyze_payoffs_fn
            
            # Get the selected system objective
            selected_objective = "reducing child poverty"  # Default
            if results.get('outcome_targets') and results.get('selected_objective_index') is not None:
                idx = results['selected_objective_index']
                if 0 <= idx < len(results['outcome_targets'].targets):
                    selected_objective = results['outcome_targets'].targets[idx].metric_name
            
            print(f"DEBUG: Selected objective: {selected_objective}")
            
            # Generate analysis
            analysis = analyze_payoffs_fn(
                problem_description=results['problem'],
                actors=results['payoffs_table'].actors,
                system_objective=selected_objective
            )
            
            print(f"DEBUG: Analysis result type: {type(analysis)}")
            
            if analysis:
                results['payoffs_analysis'] = analysis
                results['payoffs_analysis_error'] = False
                print(f"Payoff analysis generated successfully")
            else:
                results['payoffs_analysis_error'] = True
                print("Payoff analysis returned no data")
            
        except Exception as e:
            print(f"Error during payoff analysis: {e}")
            import traceback
            traceback.print_exc()
            results['payoffs_analysis_error'] = True
    else:
        print("No payoff data available for analysis")
        results['payoffs_analysis_error'] = True
    
    return redirect(url_for('hello_world') + '#step-5-analyse-payoffs')

@app.route('/get_simulation_data')
def get_simulation_data():
    """Model data for /simulate: target, value per unit and every actor's strategies."""
    table = results.get('payoffs_table')
    if not table or not table.actors:
        return jsonify({"error": "No payoffs data available"}), 404
    objective = _selected_objective() or table.objective
    if not objective:
        return jsonify({"error": "No outcome target selected"}), 404
    return jsonify({
        "success": True,
        "baseline": objective['baseline'],
        "target": objective['target'],
        "unit": objective.get('unit', ''),
        "metric_name": objective.get('metric_name', ''),
        "value_per_unit_gbp_m": table.value_per_unit_gbp_m,
        "value_per_unit_low": getattr(table, 'value_per_unit_low', None),
        "value_per_unit_high": getattr(table, 'value_per_unit_high', None),
        "interactions": getattr(table, 'interactions', []),
        "include_interactions": request.args.get('include_interactions', '1') != '0',
        "actors": [
            {"sector": a.sector, "weight": a.weight,
             "strategies": [s.model_dump() for s in a.strategies]}
            for a in table.actors
        ],
    })

@app.route('/store_simulation_results', methods=['POST'])
def store_simulation_results():
    """Store simulation results in the results dictionary"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        # Store the simulation results
        results['simulation_results'] = data
        results['simulation_error'] = False
        
        return jsonify({"success": True})
        
    except Exception as e:
        print(f"Error storing simulation results: {e}")
        results['simulation_error'] = True
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Open browser in a separate thread
    import threading
    def open_browser():
        # Give the server a moment to start
        import time
        time.sleep(1.5)
        # Open the browser
        webbrowser.open('http://localhost:5001')

    # Start the browser thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run Flask in the main thread (without debug for threading stability)
    print("Starting server at http://localhost:5001")
    print("Press Ctrl+C to exit...")
    
    try:
        app.run(host='0.0.0.0', port=5001)
    except KeyboardInterrupt:
        print("Shutting down...")