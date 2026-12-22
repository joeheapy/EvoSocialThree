from flask import Blueprint, request, jsonify, current_app

from simulation import analyse, model_from_payload, DEFAULT_MAX_EPOCHS

sim_bp = Blueprint('simulation', __name__)


@sim_bp.route('/simulate', methods=['POST'])
def simulate():
    """Simulate the system without incentives, find the cheapest incentive
    package that reaches the target, and simulate again with it."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON data provided"}), 400
    try:
        model = model_from_payload(data)
        max_epochs = int(data.get('max_epochs', DEFAULT_MAX_EPOCHS))
        return jsonify(analyse(model, max_epochs))
    except (ValueError, KeyError, TypeError) as e:
        return jsonify({"error": f"Invalid input data: {e}"}), 400
    except Exception as e:
        if current_app.config.get("DEBUG"):
            import traceback
            traceback.print_exc()
        return jsonify({"error": f"Simulation failed: {e}"}), 500
