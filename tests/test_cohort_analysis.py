"""
Test suite for cohort analysis module.
"""
import pytest
import pandas as pd

from src.data_loader import generate_synthetic_clinical_data
from src.cohort_analysis import (
    compare_cohorts,
    statistical_comparison,
    dosage_effectiveness_analysis,
    compliance_impact_analysis,
    timeline_analysis
)


class TestCohortAnalysis:
    """Test cases for cohort analysis functionality."""
    
    @pytest.fixture
    def clinical_data(self):
        """Generate test dataset."""
        return generate_synthetic_clinical_data(num_patients=150, days_per_patient=25, seed=42)
    
    def test_compare_cohorts(self, clinical_data):
        """Test cohort comparison."""
        comparison = compare_cohorts(clinical_data)
        
        assert isinstance(comparison, dict)
        assert len(comparison) >= 1  # At least one cohort
        
        for cohort_name, cohort_data in comparison.items():
            assert 'patient_count' in cohort_data
            assert 'avg_outcome_score' in cohort_data
            assert 'adverse_event_rate' in cohort_data
    
    def test_statistical_comparison(self, clinical_data):
        """Test statistical comparison between cohorts."""
        stats = statistical_comparison(clinical_data)
        
        # Should have error only if < 2 cohorts
        if 'error' not in stats:
            assert 't_test' in stats
            assert 'mann_whitney_u' in stats
            assert 'significant' in stats['t_test']
    
    def test_dosage_effectiveness(self, clinical_data):
        """Test dosage effectiveness analysis."""
        analysis = dosage_effectiveness_analysis(clinical_data)
        
        assert isinstance(analysis, dict)
        for dosage_key, dosage_data in analysis.items():
            assert 'avg_outcome' in dosage_data
            assert 'record_count' in dosage_data
    
    def test_compliance_impact(self, clinical_data):
        """Test compliance impact analysis."""
        analysis = compliance_impact_analysis(clinical_data)
        
        assert isinstance(analysis, dict)
        # Should have multiple compliance tiers
        assert len(analysis) >= 1
    
    def test_timeline_analysis(self, clinical_data):
        """Test timeline analysis."""
        analysis = timeline_analysis(clinical_data)
        
        assert isinstance(analysis, dict)
        assert len(analysis) > 0
        
        for day_key, day_data in analysis.items():
            assert 'avg_outcome' in day_data
            assert 'adverse_event_rate' in day_data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
