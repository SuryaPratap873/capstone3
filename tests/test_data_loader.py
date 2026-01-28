"""
Test suite for data loading module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.data_loader import (
    generate_synthetic_clinical_data,
    load_clinical_data,
    preprocess_data,
    get_patient_summary
)


class TestDataLoader:
    """Test cases for data loading functionality."""
    
    @pytest.fixture
    def synthetic_data(self):
        """Generate test dataset."""
        return generate_synthetic_clinical_data(num_patients=50, days_per_patient=10, seed=42)
    
    def test_generate_synthetic_data(self, synthetic_data):
        """Test synthetic data generation."""
        assert len(synthetic_data) == 500  # 50 patients * 10 days
        assert synthetic_data['patient_id'].nunique() == 50
        assert all(col in synthetic_data.columns for col in [
            'patient_id', 'trial_day', 'dosage_mg', 'compliance_pct',
            'adverse_event_flag', 'doctor_notes', 'outcome_score', 'cohort'
        ])
    
    def test_synthetic_data_ranges(self, synthetic_data):
        """Test that synthetic data values are within expected ranges."""
        assert synthetic_data['dosage_mg'].isin([50, 75, 100]).all()
        assert (synthetic_data['compliance_pct'] >= 50).all()
        assert (synthetic_data['compliance_pct'] <= 100).all()
        assert synthetic_data['adverse_event_flag'].isin([0, 1]).all()
        assert (synthetic_data['outcome_score'] >= 40).all()
        assert (synthetic_data['outcome_score'] <= 100).all()
    
    def test_save_and_load_data(self, synthetic_data):
        """Test saving and loading data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "test_data.csv"
            synthetic_data.to_csv(filepath, index=False)
            
            loaded_data = load_clinical_data(str(filepath))
            assert len(loaded_data) == len(synthetic_data)
            assert pd.to_datetime(loaded_data['visit_date']).dtype == 'datetime64[ns]'
    
    def test_preprocess_data(self, synthetic_data):
        """Test data preprocessing."""
        processed = preprocess_data(synthetic_data.copy())
        
        # Check no missing values in critical columns
        assert processed[['patient_id', 'dosage_mg', 'compliance_pct']].isnull().sum().sum() == 0
        
        # Check data types
        assert processed['patient_id'].dtype == object
        assert processed['dosage_mg'].dtype == np.floating
    
    def test_patient_summary(self, synthetic_data):
        """Test patient summary generation."""
        patient_id = synthetic_data['patient_id'].iloc[0]
        summary = get_patient_summary(synthetic_data, patient_id)
        
        assert summary['patient_id'] == patient_id
        assert 'total_visits' in summary
        assert 'avg_dosage' in summary
        assert 'avg_compliance' in summary
        assert 'adverse_events' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
