"""
Cohort comparison and statistical analysis tools.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple
from scipy import stats


def compare_cohorts(df: pd.DataFrame) -> Dict:
    """
    Compare outcomes between cohorts A and B.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with cohort comparison results
    """
    results = {}
    
    for cohort in df['cohort'].unique():
        cohort_data = df[df['cohort'] == cohort]
        results[cohort] = {
            'patient_count': cohort_data['patient_id'].nunique(),
            'total_records': len(cohort_data),
            'avg_dosage': round(cohort_data['dosage_mg'].mean(), 2),
            'std_dosage': round(cohort_data['dosage_mg'].std(), 2),
            'avg_compliance': round(cohort_data['compliance_pct'].mean(), 2),
            'std_compliance': round(cohort_data['compliance_pct'].std(), 2),
            'adverse_event_rate': round(cohort_data['adverse_event_flag'].mean(), 3),
            'avg_outcome_score': round(cohort_data['outcome_score'].mean(), 2),
            'std_outcome_score': round(cohort_data['outcome_score'].std(), 2),
            'min_outcome': round(cohort_data['outcome_score'].min(), 2),
            'max_outcome': round(cohort_data['outcome_score'].max(), 2),
        }
    
    return results


def statistical_comparison(df: pd.DataFrame) -> Dict:
    """
    Perform statistical tests between cohorts.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with test results
    """
    cohorts = df['cohort'].unique()
    
    if len(cohorts) < 2:
        return {'error': 'Need at least 2 cohorts for comparison'}
    
    cohort_a_outcomes = df[df['cohort'] == cohorts[0]]['outcome_score']
    cohort_b_outcomes = df[df['cohort'] == cohorts[1]]['outcome_score']
    
    # T-test
    t_stat, t_pvalue = stats.ttest_ind(cohort_a_outcomes, cohort_b_outcomes)
    
    # Mann-Whitney U test (non-parametric alternative)
    u_stat, u_pvalue = stats.mannwhitneyu(cohort_a_outcomes, cohort_b_outcomes)
    
    return {
        'cohort_a': str(cohorts[0]),
        'cohort_b': str(cohorts[1]),
        't_test': {
            'statistic': round(t_stat, 4),
            'p_value': round(t_pvalue, 4),
            'significant': t_pvalue < 0.05
        },
        'mann_whitney_u': {
            'statistic': round(u_stat, 4),
            'p_value': round(u_pvalue, 4),
            'significant': u_pvalue < 0.05
        }
    }


def dosage_effectiveness_analysis(df: pd.DataFrame) -> Dict:
    """
    Analyze relationship between dosage and outcome.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with dosage effectiveness analysis
    """
    results = {}
    
    for dosage in sorted(df['dosage_mg'].unique()):
        dosage_data = df[df['dosage_mg'] == dosage]
        results[f'{dosage}mg'] = {
            'record_count': len(dosage_data),
            'patient_count': dosage_data['patient_id'].nunique(),
            'avg_outcome': round(dosage_data['outcome_score'].mean(), 2),
            'std_outcome': round(dosage_data['outcome_score'].std(), 2),
            'avg_compliance': round(dosage_data['compliance_pct'].mean(), 2),
            'adverse_event_rate': round(dosage_data['adverse_event_flag'].mean(), 3),
        }
    
    return results


def compliance_impact_analysis(df: pd.DataFrame) -> Dict:
    """
    Analyze impact of compliance on outcomes.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with compliance impact analysis
    """
    # Divide patients into compliance tiers
    df_copy = df.copy()
    df_copy['compliance_tier'] = pd.cut(
        df_copy['compliance_pct'],
        bins=[0, 70, 85, 100],
        labels=['Low (<70%)', 'Medium (70-85%)', 'High (>85%)']
    )
    
    results = {}
    for tier in ['Low (<70%)', 'Medium (70-85%)', 'High (>85%)']:
        tier_data = df_copy[df_copy['compliance_tier'] == tier]
        if len(tier_data) > 0:
            results[tier] = {
                'record_count': len(tier_data),
                'patient_count': tier_data['patient_id'].nunique(),
                'avg_outcome': round(tier_data['outcome_score'].mean(), 2),
                'std_outcome': round(tier_data['outcome_score'].std(), 2),
                'adverse_event_rate': round(tier_data['adverse_event_flag'].mean(), 3),
            }
    
    return results


def timeline_analysis(df: pd.DataFrame) -> Dict:
    """
    Analyze outcomes over trial timeline.
    
    Args:
        df: Clinical trial DataFrame
    
    Returns:
        Dictionary with timeline analysis by day
    """
    results = {}
    
    for day in sorted(df['trial_day'].unique()):
        day_data = df[df['trial_day'] == day]
        results[f'Day {int(day)}'] = {
            'record_count': len(day_data),
            'avg_outcome': round(day_data['outcome_score'].mean(), 2),
            'adverse_event_rate': round(day_data['adverse_event_flag'].mean(), 3),
            'avg_compliance': round(day_data['compliance_pct'].mean(), 2),
        }
    
    return results
