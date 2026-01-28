"""
Scenario simulation tools for modeling dosage changes and their impacts.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def simulate_dosage_change(
    df: pd.DataFrame,
    patient_id: str,
    new_dosage: float,
    days_ahead: int = 10
) -> Dict:
    """
    Simulate outcome impact of dosage change for a patient.
    
    Args:
        df: Clinical trial DataFrame
        patient_id: Target patient ID
        new_dosage: New dosage in mg
        days_ahead: Number of days to simulate
    
    Returns:
        Dictionary with simulation results
    """
    patient_data = df[df['patient_id'] == patient_id]
    
    if patient_data.empty:
        return {'error': f'Patient {patient_id} not found'}
    
    current_avg_outcome = patient_data['outcome_score'].mean()
    current_avg_compliance = patient_data['compliance_pct'].mean()
    current_dosage = patient_data['dosage_mg'].iloc[-1]
    adverse_history = patient_data['adverse_event_flag'].sum()
    
    # Simple simulation model
    dosage_effect = (new_dosage - current_dosage) * 0.15  # 0.15 per mg
    adverse_risk = 0.1 if adverse_history > 2 else 0.05
    
    projected_outcome = current_avg_outcome + dosage_effect
    projected_outcome = np.clip(projected_outcome, 40, 100)
    
    # Simulate days ahead
    simulated_days = []
    for day in range(1, days_ahead + 1):
        daily_outcome = projected_outcome + np.random.normal(0, 3)
        daily_outcome = np.clip(daily_outcome, 40, 100)
        
        adverse_event = 1 if np.random.random() < adverse_risk else 0
        
        simulated_days.append({
            'simulated_day': day,
            'projected_dosage': new_dosage,
            'projected_outcome': round(daily_outcome, 2),
            'adverse_risk': adverse_risk,
            'expected_adverse': adverse_event
        })
    
    return {
        'patient_id': patient_id,
        'current_dosage': current_dosage,
        'new_dosage': new_dosage,
        'current_avg_outcome': round(current_avg_outcome, 2),
        'projected_avg_outcome': round(projected_outcome, 2),
        'expected_improvement': round(projected_outcome - current_avg_outcome, 2),
        'adverse_risk_estimate': round(adverse_risk, 3),
        'simulation_days': simulated_days,
        'recommendation': _get_dosage_recommendation(projected_outcome, adverse_risk)
    }


def simulate_compliance_improvement(
    df: pd.DataFrame,
    patient_id: str,
    improvement_pct: float = 10,
    days_ahead: int = 10
) -> Dict:
    """
    Simulate outcome improvement with compliance enhancement.
    
    Args:
        df: Clinical trial DataFrame
        patient_id: Target patient ID
        improvement_pct: Percentage point improvement in compliance
        days_ahead: Number of days to simulate
    
    Returns:
        Dictionary with simulation results
    """
    patient_data = df[df['patient_id'] == patient_id]
    
    if patient_data.empty:
        return {'error': f'Patient {patient_id} not found'}
    
    current_avg_compliance = patient_data['compliance_pct'].mean()
    current_avg_outcome = patient_data['outcome_score'].mean()
    new_compliance = min(100, current_avg_compliance + improvement_pct)
    
    # Compliance improvement effect
    compliance_delta = new_compliance - current_avg_compliance
    outcome_improvement = compliance_delta * 0.25  # 0.25 per compliance %
    projected_outcome = current_avg_outcome + outcome_improvement
    projected_outcome = np.clip(projected_outcome, 40, 100)
    
    simulated_days = []
    for day in range(1, days_ahead + 1):
        daily_outcome = projected_outcome + np.random.normal(0, 2)
        daily_outcome = np.clip(daily_outcome, 40, 100)
        
        simulated_days.append({
            'simulated_day': day,
            'projected_compliance': round(new_compliance, 2),
            'projected_outcome': round(daily_outcome, 2)
        })
    
    return {
        'patient_id': patient_id,
        'current_compliance': round(current_avg_compliance, 2),
        'projected_compliance': round(new_compliance, 2),
        'compliance_improvement': improvement_pct,
        'current_avg_outcome': round(current_avg_outcome, 2),
        'projected_avg_outcome': round(projected_outcome, 2),
        'expected_improvement': round(projected_outcome - current_avg_outcome, 2),
        'simulation_days': simulated_days
    }


def compare_dosage_scenarios(
    df: pd.DataFrame,
    patient_id: str,
    dosage_options: Optional[List[float]] = None
) -> Dict:
    """
    Compare multiple dosage scenarios for a patient.
    
    Args:
        df: Clinical trial DataFrame
        patient_id: Target patient ID
        dosage_options: List of dosages to compare
    
    Returns:
        Dictionary comparing scenarios
    """
    if dosage_options is None:
        dosage_options = [50, 75, 100]
    
    patient_data = df[df['patient_id'] == patient_id]
    if patient_data.empty:
        return {'error': f'Patient {patient_id} not found'}
    
    current_avg_outcome = patient_data['outcome_score'].mean()
    current_dosage = patient_data['dosage_mg'].iloc[-1]
    
    scenarios = []
    for dosage in dosage_options:
        dosage_effect = (dosage - current_dosage) * 0.15
        projected_outcome = np.clip(current_avg_outcome + dosage_effect, 40, 100)
        
        scenarios.append({
            'dosage': dosage,
            'projected_outcome': round(projected_outcome, 2),
            'improvement': round(projected_outcome - current_avg_outcome, 2),
            'recommendation': 'Increase' if projected_outcome > current_avg_outcome else 'Decrease' if projected_outcome < current_avg_outcome else 'Maintain'
        })
    
    return {
        'patient_id': patient_id,
        'current_dosage': current_dosage,
        'current_avg_outcome': round(current_avg_outcome, 2),
        'scenarios': scenarios
    }


def _get_dosage_recommendation(outcome: float, adverse_risk: float) -> str:
    """Generate dosage recommendation based on outcome and adverse risk."""
    if outcome < 60 or adverse_risk > 0.15:
        return 'Dosage adjustment needed - consult physician'
    elif outcome > 85 and adverse_risk < 0.08:
        return 'Current dosage appears effective - continue monitoring'
    else:
        return 'Maintain current dosage with close monitoring'


def population_scenario(df: pd.DataFrame, dosage_change: float) -> Dict:
    """
    Simulate impact of dosage change across entire cohort.
    
    Args:
        df: Clinical trial DataFrame
        dosage_change: Change in dosage (e.g., +10 for +10mg)
    
    Returns:
        Population-level impact analysis
    """
    patient_ids = df['patient_id'].unique()
    
    simulations = []
    for patient_id in patient_ids:
        patient_data = df[df['patient_id'] == patient_id]
        current_dosage = patient_data['dosage_mg'].iloc[-1]
        new_dosage = current_dosage + dosage_change
        new_dosage = np.clip(new_dosage, 25, 150)  # Bounds on dosage
        
        current_outcome = patient_data['outcome_score'].mean()
        dosage_effect = (new_dosage - current_dosage) * 0.15
        projected_outcome = np.clip(current_outcome + dosage_effect, 40, 100)
        
        simulations.append({
            'patient_id': patient_id,
            'current_dosage': current_dosage,
            'new_dosage': new_dosage,
            'current_outcome': round(current_outcome, 2),
            'projected_outcome': round(projected_outcome, 2),
            'improvement': round(projected_outcome - current_outcome, 2)
        })
    
    simulations_df = pd.DataFrame(simulations)
    
    return {
        'dosage_change': dosage_change,
        'population_size': len(patient_ids),
        'avg_current_outcome': round(simulations_df['current_outcome'].mean(), 2),
        'avg_projected_outcome': round(simulations_df['projected_outcome'].mean(), 2),
        'population_improvement': round(
            simulations_df['projected_outcome'].mean() - simulations_df['current_outcome'].mean(), 2
        ),
        'patients_improving': int((simulations_df['improvement'] > 0).sum()),
        'patients_worsening': int((simulations_df['improvement'] < 0).sum()),
        'sample_simulations': simulations[:5]  # Show first 5
    }
