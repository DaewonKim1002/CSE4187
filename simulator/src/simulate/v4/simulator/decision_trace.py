"""Private, RNG-free evidence for one planned action per customer."""
import json

import numpy as np
import pandas as pd


ACTIONS = ("view", "cart", "remove", "purchase", "end")


def record_first_planned_action(state, snapshot, planning_at, planned_at, probabilities, action, context):
    """Keep the actual first post-snapshot draw, including subsequently censored plans."""
    if ("first_planned_action_trace" in state
            or not snapshot <= planning_at < snapshot + pd.Timedelta(weeks=4)):
        return
    values = np.asarray([probabilities.get(key, 0.) for key in ACTIONS], dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0
            or action not in ACTIONS or values[ACTIONS.index(action)] <= 0):
        raise ValueError("first planned action requires its actual supported probability distribution")
    values = values / values.sum()
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"unsupported private action context: {type(value).__name__}")
    state["first_planned_action_trace"] = {
        **{f"first_action_probability_{key}": float(p) for key, p in zip(ACTIONS, values)},
        "first_planned_action": action, "first_planning_at": planning_at,
        "first_planned_at": planned_at,
        "first_planned_context": json.dumps(context, sort_keys=True, allow_nan=False, default=scalar),
        "first_action_mask": json.dumps(dict(zip(ACTIONS, (values > 0).tolist())), sort_keys=True),
    }
