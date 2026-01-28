"""
Data loading and preprocessing utilities for clinical trial data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


def generate_synthetic_clinical_data(
    num_patients: int = 200,
    days_per_patient: int = 30,
    seed: int = 42,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Generate synthetic clinical trial data.
    
    Args:
        num_patients: Number of patients in trial
        days_per_patient: Number of trial days per patient
        seed: Random seed for reproducibility
        output_path: Optional path to save CSV
    
    Returns:
        DataFrame with clinical trial data
    """
    np.random.seed(seed)
    
    patient_ids = [f"P{str(i).zfill(3)}" for i in range(1, num_patients + 1)]
    cohorts = ['A', 'B']
    
    records = []
    for pid in patient_ids:
        cohort = np.random.choice(cohorts)
        for day in range(1, days_per_patient + 1):
            dosage = np.random.choice([50, 75, 100])
            compliance = np.clip(np.random.normal(90, 10), 50, 100)
            adverse_event = np.random.choice([0, 1], p=[0.9, 0.1])
            
            # Simulate outcome score
            base_score = 80 + (dosage - 50) * 0.2 + (compliance - 90) * 0.3 - adverse_event * 15
            outcome = np.clip(np.random.normal(base_score, 5), 40, 100)
            
            notes_templates = [
                "Patient stable, no complaints.",
                "Mild headache reported, advised rest.",
                "Fatigue noted, monitoring ongoing.",
                "Symptoms improving with current dosage.",
                "Adverse reaction observed, dosage adjustment needed."
            ]
            notes = np.random.choice(notes_templates, p=[0.5, 0.2, 0.15, 0.1, 0.05])
            
            visit_date = pd.Timestamp('2024-01-01') + pd.Timedelta(days=day - 1)
            records.append([
                pid, day, dosage, compliance, adverse_event,
                notes, outcome, cohort, visit_date
            ])
    
    df = pd.DataFrame(records, columns=[
        'patient_id', 'trial_day', 'dosage_mg', 'compliance_pct',
        'adverse_event_flag', 'doctor_notes', 'outcome_score', 'cohort', 'visit_date'
    ])
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")
    
    return df


def load_clinical_data(filepath: str) -> pd.DataFrame:
    """Load clinical trial data from CSV."""
    df = pd.read_csv(filepath)
    df['visit_date'] = pd.to_datetime(df['visit_date'])
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess clinical data.
    
    Args:
        df: Raw clinical data
    
    Returns:
        Cleaned and processed DataFrame
    """
    df = df.copy()
    
    # Handle missing values
    df['doctor_notes'] = df['doctor_notes'].fillna("No notes recorded.")
    
    # Ensure data types
    df['patient_id'] = df['patient_id'].astype(str)
    df['trial_day'] = df['trial_day'].astype(int)
    df['dosage_mg'] = df['dosage_mg'].astype(float)
    df['compliance_pct'] = df['compliance_pct'].astype(float)
    df['adverse_event_flag'] = df['adverse_event_flag'].astype(int)
    df['outcome_score'] = df['outcome_score'].astype(float)
    df['cohort'] = df['cohort'].astype(str)
    df['visit_date'] = pd.to_datetime(df['visit_date'])
    
    return df


def get_patient_summary(df: pd.DataFrame, patient_id: str) -> dict:
    """Get summary statistics for a specific patient."""
    patient_data = df[df['patient_id'] == patient_id]
    
    if patient_data.empty:
        return {}
    
    return {
        'patient_id': patient_id,
        'total_visits': len(patient_data),
        'avg_dosage': patient_data['dosage_mg'].mean(),
        'avg_compliance': patient_data['compliance_pct'].mean(),
        'adverse_events': patient_data['adverse_event_flag'].sum(),
        'avg_outcome_score': patient_data['outcome_score'].mean(),
        'cohort': patient_data['cohort'].iloc[0],
        'final_outcome': patient_data.iloc[-1]['outcome_score'] if len(patient_data) > 0 else None,
    }
