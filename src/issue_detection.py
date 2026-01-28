"""
Issue detection tools for identifying non-compliance, adverse events, and anomalies.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


def detect_non_compliance(
    df: pd.DataFrame,
    compliance_threshold: float = 75.0
) -> List[Dict]:
    """
    Detect patients with low compliance.
    
    Args:
        df: Clinical trial DataFrame
        compliance_threshold: Minimum acceptable compliance %
    
    Returns:
        List of non-compliant patient records
    """
    non_compliant = []
    
    for patient_id in df['patient_id'].unique():
        patient_data = df[df['patient_id'] == patient_id]
        avg_compliance = patient_data['compliance_pct'].mean()
        
        if avg_compliance < compliance_threshold:
            non_compliant.append({
                'patient_id': patient_id,
                'avg_compliance': round(avg_compliance, 2),
                'visits_below_threshold': len(patient_data[patient_data['compliance_pct'] < compliance_threshold]),
                'total_visits': len(patient_data),
                'cohort': patient_data['cohort'].iloc[0]
            })
    
    return sorted(non_compliant, key=lambda x: x['avg_compliance'])


def detect_adverse_events(df: pd.DataFrame) -> List[Dict]:
    """
    Detect patients with adverse events.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        List of adverse event records
    """
    adverse_patients = []
    
    for patient_id in df['patient_id'].unique():
        patient_data = df[df['patient_id'] == patient_id]
        adverse_count = patient_data['adverse_event_flag'].sum()
        
        if adverse_count > 0:
            adverse_visits = patient_data[patient_data['adverse_event_flag'] == 1]
            adverse_patients.append({
                'patient_id': patient_id,
                'adverse_event_count': int(adverse_count),
                'adverse_event_rate': round(adverse_count / len(patient_data), 3),
                'first_adverse_day': adverse_visits.iloc[0]['trial_day'],
                'avg_outcome_after_adverse': round(adverse_visits['outcome_score'].mean(), 2),
                'cohort': patient_data['cohort'].iloc[0]
            })
    
    return sorted(adverse_patients, key=lambda x: x['adverse_event_count'], reverse=True)


def detect_anomalies(
    df: pd.DataFrame,
    outcome_std_threshold: float = 2.0
) -> List[Dict]:
    """
    Detect unusual patterns in patient outcomes using statistical methods.
    
    Args:
        df: Clinical trial DataFrame
        outcome_std_threshold: Number of standard deviations for anomaly detection
    
    Returns:
        List of anomalous records
    """
    anomalies = []
    
    for patient_id in df['patient_id'].unique():
        patient_data = df[df['patient_id'] == patient_id]
        outcomes = patient_data['outcome_score'].values
        
        # Calculate z-scores
        mean_outcome = outcomes.mean()
        std_outcome = outcomes.std()
        
        if std_outcome > 0:
            z_scores = np.abs((outcomes - mean_outcome) / std_outcome)
            anomalous_visits = z_scores > outcome_std_threshold
            
            if anomalous_visits.any():
                anomalies.append({
                    'patient_id': patient_id,
                    'anomaly_count': int(anomalous_visits.sum()),
                    'mean_outcome': round(mean_outcome, 2),
                    'outcome_volatility': round(std_outcome, 2),
                    'cohort': patient_data['cohort'].iloc[0]
                })
    
    return sorted(anomalies, key=lambda x: x['anomaly_count'], reverse=True)


def detect_efficacy_issues(
    df: pd.DataFrame,
    efficacy_threshold: float = 60.0
) -> List[Dict]:
    """
    Detect patients with poor drug efficacy (low outcome scores).
    
    Args:
        df: Clinical trial DataFrame
        efficacy_threshold: Minimum acceptable outcome score
    
    Returns:
        List of poor efficacy records
    """
    efficacy_issues = []
    
    for patient_id in df['patient_id'].unique():
        patient_data = df[df['patient_id'] == patient_id]
        avg_outcome = patient_data['outcome_score'].mean()
        
        if avg_outcome < efficacy_threshold:
            efficacy_issues.append({
                'patient_id': patient_id,
                'avg_outcome_score': round(avg_outcome, 2),
                'visits_below_threshold': len(patient_data[patient_data['outcome_score'] < efficacy_threshold]),
                'total_visits': len(patient_data),
                'cohort': patient_data['cohort'].iloc[0],
                'avg_dosage': round(patient_data['dosage_mg'].mean(), 2)
            })
    
    return sorted(efficacy_issues, key=lambda x: x['avg_outcome_score'])


def generate_issue_report(df: pd.DataFrame) -> Dict:
    """
    Generate comprehensive issue detection report.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with all detected issues
    """
    return {
        'non_compliance': detect_non_compliance(df),
        'adverse_events': detect_adverse_events(df),
        'anomalies': detect_anomalies(df),
        'efficacy_issues': detect_efficacy_issues(df),
        'summary': {
            'total_patients': df['patient_id'].nunique(),
            'total_records': len(df),
            'non_compliant_count': len(detect_non_compliance(df)),
            'adverse_event_patients': len(detect_adverse_events(df)),
            'anomalous_patients': len(detect_anomalies(df)),
            'poor_efficacy_patients': len(detect_efficacy_issues(df))
        }
    }
