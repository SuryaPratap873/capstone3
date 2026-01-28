"""
Test suite for agent core module.
"""
import pytest
import pandas as pd

from src.data_loader import generate_synthetic_clinical_data
from src.agent.agent_core import ClinicalInsightsAgent
from src.agent.memory import AgentMemory


class TestAgentMemory:
    """Test cases for agent memory."""
    
    def test_memory_initialization(self):
        """Test memory initialization."""
        memory = AgentMemory(max_messages=50)
        
        assert len(memory.messages) == 0
        assert memory.max_messages == 50
    
    def test_add_message(self):
        """Test adding messages to memory."""
        memory = AgentMemory()
        
        memory.add_message('user', 'Test message')
        assert len(memory.messages) == 1
        assert memory.messages[0].role == 'user'
    
    def test_context_storage(self):
        """Test context storage."""
        memory = AgentMemory()
        
        memory.set_context('test_key', 'test_value')
        assert memory.get_context('test_key') == 'test_value'
    
    def test_conversation_history(self):
        """Test conversation history retrieval."""
        memory = AgentMemory()
        
        memory.add_message('user', 'First message')
        memory.add_message('agent', 'First response')
        
        history = memory.get_conversation_history()
        assert len(history) == 2
        assert history[0]['role'] == 'user'
        assert history[1]['role'] == 'agent'


class TestClinicalInsightsAgent:
    """Test cases for clinical insights agent."""
    
    @pytest.fixture
    def synthetic_data(self):
        """Generate test dataset."""
        return generate_synthetic_clinical_data(num_patients=50, days_per_patient=15, seed=42)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        # Agent should initialize even without GenAI
        agent = ClinicalInsightsAgent()
        
        assert agent.memory is not None
        assert agent.analysis_results == {}
    
    def test_load_data(self, synthetic_data):
        """Test data loading."""
        agent = ClinicalInsightsAgent()
        
        # Save temp data
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            synthetic_data.to_csv(f.name, index=False)
            
            result = agent.load_data(f.name)
            
            assert result['status'] == 'success'
            assert result['patients'] == 50
            assert agent.df is not None
    
    def test_analyze_issues(self, synthetic_data):
        """Test issue analysis."""
        agent = ClinicalInsightsAgent()
        agent.df = synthetic_data
        
        issues = agent.analyze_issues()
        
        assert 'non_compliance' in issues
        assert 'adverse_events' in issues
        assert 'summary' in issues


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
