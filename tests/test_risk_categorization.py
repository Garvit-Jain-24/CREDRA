import pytest

from src.evaluation.risk_categorization import categorize_risk


# Test Low Risk
def test_low_risk():
    assert categorize_risk(0.20) == "Low Risk"


# Test Medium Risk
def test_medium_risk():
    assert categorize_risk(0.50) == "Medium Risk"


# Test High Risk
def test_high_risk():
    assert categorize_risk(0.85) == "High Risk"


# Test Invalid Probability
def test_invalid_probability():
    with pytest.raises(ValueError):
        categorize_risk(1.5)


# Test Invalid Datatype
def test_invalid_datatype():
    with pytest.raises(TypeError):
        categorize_risk("0.5")


# Boundary Testing
def test_low_risk_boundary():
    assert categorize_risk(0.2999) == "Low Risk"


def test_medium_risk_boundary():
    assert categorize_risk(0.30) == "Medium Risk"


def test_medium_risk_upper_boundary():
    assert categorize_risk(0.6999) == "Medium Risk"


def test_high_risk_boundary():
    assert categorize_risk(0.70) == "High Risk"