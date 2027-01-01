def categorize_risk(default_probability):

    if not isinstance(default_probability, (int, float)) or isinstance(default_probability, bool):
        raise TypeError("Probability must be a number")

    if not 0 <= default_probability <= 1:
        raise ValueError("Probability must be between 0 and 1")

    if default_probability < 0.30:
        return "Low Risk"

    elif default_probability < 0.70:
        return "Medium Risk"

    else:
        return "High Risk"


