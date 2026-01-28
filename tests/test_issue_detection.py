"""
Test suite for issue detection module.
"""
import pytest
import pandas as pd
import numpy as np

from src.data_loader import generate_synthetic_clinical_data
from src.issue_detection import (
    detect_non_compliance,
    detect_adverse_events,
    detect_anomalies,
    detect_efficacy_issues,
    generate_issue_report
)


class TestIssueDetection:
    """Test cases for issue detection functionality."""
    
    @pytest.fixture
    def clinical_data(self):
        """Generate test dataset."""
        return generate_synthetic_clinical_data(num_patients=100, days_per_patient=20, seed=42)
    
    def test_detect_non_compliance(self, clinical_data):
        """Test non-compliance detection."""
        non_compliant = detect_non_compliance(clinical_data, compliance_threshold=75)
        
        assert isinstance(non_compliant, list)
        assert all('patient_id' in item for item in non_compliant)
        assert all('avg_compliance' in item for item in non_compliant)
        assert all(item['avg_compliance'] < 75 for item in non_compliant)
    
    def test_detect_adverse_events(self, clinical_data):
        """Test adverse event detection."""
        adverse = detect_adverse_events(clinical_data)
        
        assert isinstance(adverse, list)
        assert all('adverse_event_count' in item for item in adverse)
        assert all(item['adverse_event_count'] > 0 for item in adverse)
    
    def test_detect_anomalies(self, clinical_data):
        """Test anomaly detection."""
        anomalies = detect_anomalies(clinical_data, outcome_std_threshold=2.0)
        
        assert isinstance(anomalies, list)
        assert all('anomaly_count' in item for item in anomalies)
    
    def test_detect_efficacy_issues(self, clinical_data):
        """Test efficacy issue detection."""
        efficacy_issues = detect_efficacy_issues(clinical_data, efficacy_threshold=60)
        
        assert isinstance(efficacy_issues, list)
        assert all('avg_outcome_score' in item for item in efficacy_issues)
        assert all(item['avg_outcome_score'] < 60 for item in efficacy_issues)
    
    def test_generate_issue_report(self, clinical_data):
        """Test comprehensive issue report generation."""
        report = generate_issue_report(clinical_data)
        
        assert 'non_compliance' in report
        assert 'adverse_events' in report
        assert 'anomalies' in report
        assert 'efficacy_issues' in report
        assert 'summary' in report
        
        assert report['summary']['total_patients'] > 0
        assert report['summary']['total_records'] > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
