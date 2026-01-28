"""
Test suite for scenario simulation module.
"""
import pytest

from src.data_loader import generate_synthetic_clinical_data
from src.scenario_simulation import (
    simulate_dosage_change,
    simulate_compliance_improvement,
    compare_dosage_scenarios,
    population_scenario
)


class TestScenarioSimulation:
    """Test cases for scenario simulation functionality."""
    
    @pytest.fixture
    def clinical_data(self):
        """Generate test dataset."""
        return generate_synthetic_clinical_data(num_patients=100, days_per_patient=20, seed=42)
    
    def test_simulate_dosage_change(self, clinical_data):
        """Test dosage change simulation."""
        patient_id = clinical_data['patient_id'].iloc[0]
        result = simulate_dosage_change(clinical_data, patient_id, 75, days_ahead=10)
        
        assert 'patient_id' in result
        assert 'current_dosage' in result
        assert 'new_dosage' in result
        assert 'projected_avg_outcome' in result
        assert 'simulation_days' in result
        assert len(result['simulation_days']) == 10
    
    def test_simulate_invalid_patient(self, clinical_data):
        """Test simulation with invalid patient ID."""
        result = simulate_dosage_change(clinical_data, "INVALID_ID", 75)
        
        assert 'error' in result
    
    def test_simulate_compliance_improvement(self, clinical_data):
        """Test compliance improvement simulation."""
        patient_id = clinical_data['patient_id'].iloc[0]
        result = simulate_compliance_improvement(
            clinical_data, patient_id, improvement_pct=10, days_ahead=10
        )
        
        assert 'patient_id' in result
        assert 'current_compliance' in result
        assert 'projected_compliance' in result
        assert 'expected_improvement' in result
        assert len(result['simulation_days']) == 10
    
    def test_compare_dosage_scenarios(self, clinical_data):
        """Test dosage scenario comparison."""
        patient_id = clinical_data['patient_id'].iloc[0]
        result = compare_dosage_scenarios(clinical_data, patient_id)
        
        assert 'patient_id' in result
        assert 'scenarios' in result
        assert len(result['scenarios']) >= 3  # Default 3 dosages
    
    def test_population_scenario(self, clinical_data):
        """Test population-level scenario."""
        result = population_scenario(clinical_data, dosage_change=10)
        
        assert 'population_size' in result
        assert 'avg_current_outcome' in result
        assert 'avg_projected_outcome' in result
        assert 'patients_improving' in result
        assert 'patients_worsening' in result


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
